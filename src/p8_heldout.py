"""exp-014 (2026-12-18): exp-008 의 역전(100× 에서 BC→GRPO·PPO 가 규칙 우세)을 학습에 쓰지 않은 항차와 새 시드로 확인한다.

왜: 코드 검수(paper/audit/code-20261218-102819.json) D2·D4·E4·T5. 지금까지 평가 64개는 전부 VSLow2 하나에서 뽑혔고
(생성자가 round_robin 인덱스를 소모해 새 env 는 항상 두 번째 목록을 고른다), VSLow2 는 학습에도 쓰였다. 평가 시드 100-163 은
exp-007 부터 설계 선택에 반복해서 쓰였다.
설계: 학습 = VSLow1·VSLow3 만(rotation random). 평가 = (가) 학습에서 뺀 항차 VSLow2, (나) 다른 적재 프로파일 VSMed1-3(전이, 앵커 2번 질문),
시드는 처음 쓰는 200-263(n=64). config 는 exp-008 의 실행 가능 config(bays8, mc144, w_s=2.0)만. 방법·예산·체크포인트는 exp-008 과 같다
(grpo / bc_grpo / ppo, 0·2400·24000 RL 에피소드, 시드 8). bc_grpo 는 RL 에피소드와 별도로 podbin 시연 240 에피소드를 더 쓴다.

사전 등록(결과 전, 2026-12-18 11:10):
  P1 (확인): (가) VSLow2 에서 24000 에피소드 시점 bc_grpo 와 ppo 가 각각 podbin, podbin_greedyfb 를 사전식(미적재 → overstow)
     부호 검정으로 이기고 Holm(방법 3 × 규칙 2 × 평가 세트 2 = 12 가족) p < 0.05 이면 exp-008 의 역전이 표본 밖에서 재현된 것이다.
     넷 중 하나라도 아니면 그 방법·규칙 쌍은 재현 실패로 보고한다.
  P2: grpo 24000 의 (가) 결과는 기준 없이 보고(exp-008 에서는 규칙 우세였다).
  P3 (전이, 탐색): (나) VSMed 에서 같은 비교를 기준 없이 보고하고 인스턴스별 TEU 용량 비를 함께 기록한다.
판정은 하지 않는다(Iron Law 2).
"""
from __future__ import annotations
import json, os, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p2_budget as P2  # noqa: E402
from p0_reeval import (Vessel, ContainerStowageEnv, RewardWeights, ActionMasker, G, RULES, episode, compare, holm,  # noqa: E402
                       STACKS, TIERS, load_lls)

CFG = dict(key="feasible/mc144_ws2.0", bays=8, mc=144, ws=2.0)
EVAL_SEEDS = tuple(range(200, 264))
TRAIN_LISTS = ("VSLow1", "VSLow3")
SETS = {"heldout_VSLow2": ("VSLow2",), "transfer_VSMed": ("VSMed1", "VSMed2", "VSMed3")}


def eval_env(cfg, vessel, ll, seed):
    env = ContainerStowageEnv(vessel, [ll], max_containers=cfg["mc"], reward_weights=RewardWeights(stability=cfg["ws"]),
                              rotation="round_robin", seed=seed)   # 목록 1개라 round_robin 소모와 무관하게 그 목록
    return ActionMasker(env, lambda e: e.action_masks())


def setup(cfg):
    vessel = Vessel(f"VS_p8_{cfg['bays']}", cfg["bays"], STACKS, TIERS, 0.1, [])
    G.VESSEL, G.MC, G.LOADLISTS = vessel, cfg["mc"], load_lls(TRAIN_LISTS)
    evl = {k: load_lls(v) for k, v in SETS.items()}

    def mk_eval(item):   # item = (세트 이름, 시드)
        name, s = item
        lls = evl[name]
        return eval_env(cfg, vessel, lls[s % len(lls)], s)
    return mk_eval, lambda seed: G.make_env(cfg["ws"], seed)


ITEMS = [(k, s) for k in SETS for s in EVAL_SEEDS]


def evaluate(mk_eval, policy):
    t0 = time.perf_counter()
    runs = [dict(episode(mk_eval(it), model=policy, seed=1000 + it[1]), set=it[0]) for it in ITEMS]
    return runs, (time.perf_counter() - t0) / len(ITEMS)


# exp-008 의 학습 코드를 그대로 쓰고 데이터 분할과 평가만 바꾼다(fork 로 작업자에 전달된다)
P2.setup, P2.evaluate, P2.CKPT_EPISODES = setup, evaluate, (0, 2400, 24000)


def rules_runs(_):
    mk_eval, _ = setup(CFG)
    return {n: [dict(episode(mk_eval(it), act_fn=fn, seed=1000 + it[1]), set=it[0]) for it in ITEMS] for n, fn in RULES.items()}


def teu_ratio(it):
    mk_eval, _ = setup(CFG)
    e = mk_eval(it).unwrapped; e.reset(seed=1000 + it[1])
    return sum(2 if e.ll.types[c.type_id].length == 40 else 1 for c in e.queue) / (CFG["bays"] * STACKS * TIERS)


def summarize(raw, rules):
    rng = np.random.default_rng(0); S, fam = {}, []
    for name in SETS:
        pick = lambda runs: [r for r in runs if r["set"] == name]  # noqa: E731
        Sn = {"rules": {n: {m: float(np.mean([x[m] for x in pick(r)])) for m in ("overstow", "unplaced", "lcg")} for n, r in rules.items()},
              "methods": {}}
        for meth in P2.METHODS:
            jobs = [j for j in raw if j["method"] == meth]
            rows = []
            for ci, ck in enumerate(P2.CKPT_EPISODES):
                per = [pick(j["ckpts"][ci]["runs"]) for j in jobs]
                g = [{m: float(np.mean([p[i][m] for p in per])) for m in ("overstow", "ov_per", "unplaced", "lcg", "ret")}
                     for i in range(len(EVAL_SEEDS))]
                row = dict(episodes=ck, means={m: float(np.mean([x[m] for x in g])) for m in g[0]},
                           per_model_overstow=[float(np.mean([x["overstow"] for x in p])) for p in per],
                           train_seconds_mean=float(np.mean([j["ckpts"][ci]["train_seconds"] for j in jobs])),
                           vs={n: compare(g, pick(rules[n]), rng) for n in ("podbin", "podbin_greedyfb")})
                if ck == P2.CKPT_EPISODES[-1]:
                    fam += [(name, meth, n) for n in ("podbin", "podbin_greedyfb")]
                rows.append(row)
            Sn["methods"][meth] = rows
        S[name] = Sn
    adj = holm([S[a]["methods"][b][-1]["vs"][c]["lex_tauNone"]["p_sign"] for a, b, c in fam])
    for (a, b, c), p in zip(fam, adj):
        S[a]["methods"][b][-1]["vs"][c]["lex_tauNone"]["p_holm"] = p
    return S


def selftest():
    mk_eval, _ = setup(CFG)
    e = mk_eval(("heldout_VSLow2", 200)).unwrapped; e.reset(seed=1200)
    assert e.ll is load_lls(("VSLow2",))[0] and len(e.queue) == CFG["mc"]   # 평가 env 가 정말 VSLow2 를 쓴다
    assert len(G.LOADLISTS) == 2 and all(ll is not load_lls(("VSLow2",))[0] for ll in G.LOADLISTS)
    assert not set(TRAIN_LISTS) & {n for v in SETS.values() for n in v}   # 학습 항차와 평가 항차가 겹치지 않는다
    assert not set(EVAL_SEEDS) & set(range(100, 164))                   # 이전 평가 시드와 겹치지 않는다
    print("selftest ok")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest(); sys.exit()
    rd = Path(os.environ["PWW_RESULT_DIR"]); rd.mkdir(parents=True, exist_ok=True)
    jobs = [(CFG, m, s) for m in P2.METHODS for s in P2.TRAIN_SEEDS]
    with Pool(len(jobs) + 2) as pool:
        rr = pool.map_async(rules_runs, [0])
        tr = pool.map_async(teu_ratio, ITEMS)
        raw = pool.map(P2.job, jobs)
        rules = rr.get()[0]; teu = tr.get()
    (rd / "raw.json").write_text(json.dumps(dict(raw=raw, rules=rules)))
    S = summarize(raw, rules)
    for name in SETS:
        t = [x for it, x in zip(ITEMS, teu) if it[0] == name]
        S[name]["teu_ratio"] = dict(min=min(t), max=max(t), mean=float(np.mean(t)))
    (rd / "metrics.json").write_text(json.dumps(dict(eval_seeds=list(EVAL_SEEDS), train_lists=TRAIN_LISTS, points=S), indent=1))
    print(f"저장: {rd}/metrics.json")

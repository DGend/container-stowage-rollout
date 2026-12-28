"""exp-021 (재투고 X1·X5·X6, 2026-12-22): 100× 예산에서 PPO·GRPO 와 규칙의 우열이 다른 구성에서도 유지되는지 확인한다.

왜: 포트/베이 스윕(exp-016)은 GRPO 240 에피소드뿐이라 R2-(1) 이 지적한 학습 부족을 그대로 안고 있다. R2-(4) "규칙이 구조적으로
약한 곳에서도 결론이 유지되나"와 R1-4 "더 큰 문제로 일반화되나"에는 충분히 학습한 정책의 값이 있어야 답이 된다. R2-(1) 은 원고의
앵커 구성에서 예산 확대를 요구했으므로 앵커(mc200)도 넣는다(TEU 용량 초과 구성임을 함께 보고).
구성: anchor/bays8_mc200, bays4_mc72(포트/베이 비 최대), bays16_mc288(가장 큰 규모, podbin_near 가 강함).
방법·예산·체크포인트·학습 항차(VSLow1·3)·시드 8개·평가 세트(VSLow2 제외 항차, VSMed 전이)는 exp-014 와 같다. 평가 시드 400-463 은
처음 쓴다. bc_grpo 는 정책 클래스 질문(X4)이 mc144 에서 이미 측정돼 뺀다.

사전 등록(결과 전, 2026-12-22):
  A1: 구성마다 VSLow2 에서 PPO 24000 이 규칙 3종(podbin, podbin_near, podbin_greedyfb)을 모두 사전식(미적재 → overstow) 부호 검정
      Holm(구성 3 × 규칙 3 = 9 가족) p < 0.05 로 이기면 그 구성에서 "충분히 학습한 PPO 가 규칙을 넘는다"고 쓴다. 하나라도 아니면
      그 구성은 "규칙을 넘지 못했다"로 쓰고, 원고의 우위 주장은 넘은 구성으로만 한정한다.
  A2: GRPO 24000 은 같은 가족 구성으로 따로 Holm 하고 기준 없이 보고한다. VSMed 와 τ 비교는 탐색으로 보고한다.
판정은 하지 않는다(Iron Law 2).
"""
from __future__ import annotations
import json, os, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p8_heldout as P8  # noqa: E402  (import 시 P2.setup·P2.evaluate·P2.CKPT_EPISODES 를 exp-014 설정으로 바꾼다)
from p0_reeval import compare, holm, lex_key, episode, RULES, STACKS, TIERS  # noqa: E402

P2 = P8.P2
CONFIGS = [dict(key="anchor/bays8_mc200", bays=8, mc=200, ws=2.0),
           dict(key="portbay/bays4_mc72", bays=4, mc=72, ws=2.0),
           dict(key="portbay/bays16_mc288", bays=16, mc=288, ws=2.0)]
METHODS = ("ppo", "grpo")
P8.EVAL_SEEDS = tuple(range(400, 464))
P8.ITEMS = [(k, s) for k in P8.SETS for s in P8.EVAL_SEEDS]
KPI = ("overstow", "ov_per", "unplaced", "util", "lcg", "ret")
STRONG = ("podbin", "podbin_near", "podbin_greedyfb")


def facts(cfg):
    """규칙 4종의 결과와 인스턴스별 TEU 용량 비·포트 수."""
    mk, _ = P2.setup(cfg)
    rules = {n: [dict(episode(mk(it), act_fn=fn, seed=1000 + it[1]), set=it[0]) for it in P8.ITEMS] for n, fn in RULES.items()}
    inst = []
    for it in P8.ITEMS:
        e = mk(it).unwrapped; e.reset(seed=1000 + it[1])
        inst.append(dict(set=it[0], ports=len({c.pod for c in e.queue}),
                         teu=sum(2 if e.ll.types[c.type_id].length == 40 else 1 for c in e.queue) / (cfg["bays"] * STACKS * TIERS)))
    return cfg["key"], rules, inst


def summarize(raw, fx):
    rng = np.random.default_rng(0); S = {}
    for key, rules, inst in fx:
        S[key] = {}
        for st in P8.SETS:
            pick = lambda runs: [r for r in runs if r["set"] == st]  # noqa: E731
            I = pick(inst)
            P = dict(teu_ratio=[min(i["teu"] for i in I), max(i["teu"] for i in I)], ports=[min(i["ports"] for i in I), max(i["ports"] for i in I)],
                     rules={n: {k: float(np.mean([x[k] for x in pick(r)])) for k in KPI} for n, r in rules.items()}, methods={})
            for m in METHODS:
                jobs = [j for j in raw if j["cfg"] == key and j["method"] == m]; rows = []
                for ci, ck in enumerate(P2.CKPT_EPISODES):
                    per = [pick(j["ckpts"][ci]["runs"]) for j in jobs]
                    g = [{k: float(np.mean([p[i][k] for p in per])) for k in KPI} for i in range(len(per[0]))]
                    rows.append(dict(episodes=ck, means={k: float(np.mean([x[k] for x in g])) for k in KPI},
                                     per_model_overstow=[float(np.mean([x["overstow"] for x in p])) for p in per],
                                     per_model_wins={n: [sum(lex_key(x) < lex_key(y) for x, y in zip(p, pick(rules[n]))) for p in per] for n in RULES},
                                     train_seconds_mean=float(np.mean([j["ckpts"][ci]["train_seconds"] for j in jobs])),
                                     vs={n: compare(g, pick(rules[n]), rng) for n in RULES}))
                P["methods"][m] = rows
            S[key][st] = P
    for st in P8.SETS:
        for m in METHODS:
            cells = [(k, n) for k in S for n in STRONG]
            c = lambda k, n: S[k][st]["methods"][m][-1]["vs"][n]["lex_tauNone"]  # noqa: E731
            for (k, n), a in zip(cells, holm([c(k, n)["p_sign"] for k, n in cells])):
                c(k, n)["p_holm"] = a
    return S


if __name__ == "__main__":
    procs = int(os.environ.get("P13_PROCS", "48"))
    if "--smoke" in sys.argv:   # 끝까지 도는지만 본다
        P2.CKPT_EPISODES = (0, 30); P2.TRAIN_SEEDS = range(1); P8.EVAL_SEEDS = (400, 401); procs = 6
        P8.ITEMS = [(k, s) for k in P8.SETS for s in P8.EVAL_SEEDS]
    assert not set(P8.EVAL_SEEDS) & set(range(8, 16)) | set(P8.EVAL_SEEDS) & set(range(100, 364))
    rd = Path(os.environ["PWW_RESULT_DIR"]); (rd / "jobs").mkdir(parents=True, exist_ok=True)
    # 오래 걸리는 것부터(PPO, 큰 구성)
    jobs = sorted([(c, m, s) for c in CONFIGS for m in METHODS for s in P2.TRAIN_SEEDS], key=lambda j: (j[1] != "ppo", -j[0]["mc"]))
    raw = []
    with Pool(procs) as pool:
        fx = pool.map(facts, CONFIGS, chunksize=1)
        (rd / "rules.json").write_text(json.dumps(fx))
        for i, r in enumerate(pool.imap_unordered(P2.job, jobs, chunksize=1), 1):
            raw.append(r)   # 작업마다 저장: 중간에 끊겨도 끝난 학습은 남는다
            (rd / "jobs" / f"{r['cfg'].replace('/', '_')}-{r['method']}-{r['seed']}.json").write_text(json.dumps(r))
            print(f"PWW_PROGRESS {i}/{len(jobs)}", flush=True)
    raw.sort(key=lambda r: (r["cfg"], r["method"], r["seed"]))
    (rd / "metrics.json").write_text(json.dumps(dict(eval_seeds=list(P8.EVAL_SEEDS), ckpt_episodes=P2.CKPT_EPISODES, points=summarize(raw, fx)), indent=1))
    print("저장:", rd / "metrics.json")

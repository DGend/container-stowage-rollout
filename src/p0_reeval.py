"""P0 (IEEE Access 재투고, 2026-12-17): 실행 가능성을 먼저 보는 평가 프로토콜로 16개 config 재평가.

왜: 기존 비교는 overstow 만 봤는데, overstow 는 '적재한' 컨테이너만 센다(stowage_env.py:232 조기 종료).
podbin 은 목표 베이가 막히면 가장 낮은 번호 베이로 보내(baselines.py:29) 적게 싣고 LCG 가 쏠린 config 가 있다.
여기서는
  1) 같은 시드로 GRPO 8개를 다시 학습해 기존 eval 시드 8-15 수치를 재현하는지 먼저 본다(결정론 확인),
  2) 새 held-out 인스턴스 64개(시드 100-163)에서 전 KPI(적재율·미적재 수·overstow·적재 1개당 overstow·|LCG|·return)를 기록하고,
  3) 사전식 비교(①미적재 수 ②|LCG|>τ 위반 ③overstow)와 podbin 대체 규칙 2개(허수아비 방지)를 더한다.
판정은 하지 않는다(사실 기록만, Iron Law 2). 통계: Wilcoxon(연속 KPI), 부호 검정(사전식 승패), Holm(16 config), 부트스트랩 95% CI.
"""
from __future__ import annotations
import json, os, sys
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from stage1_niche_check import (BENCH, Vessel, parse_loadlist, ContainerStowageEnv, RewardWeights,  # noqa: E402
                                ActionMasker, G, train_grpo, POLICIES)
from mechanism_trace import train_grpo_traced_reefer_aware  # noqa: E402

TRAIN_SEEDS = range(8)
OLD_EVAL = tuple(range(8, 16))       # 기존 원고 held-out (재현 확인용)
# 2026-12-18 검수 D2·D4·E4: 학습 항차와 평가 항차를 나누고 평가 시드를 새로 쓴다(이전 실행은 VSLow1-3 학습 + VSLow2 평가 + 시드 100-163, git 이력)
TRAIN_LISTS, EVAL_LISTS = ("VSLow1", "VSLow3"), ("VSLow2",)
NEW_EVAL = tuple(range(200, 264))  # 이전 이름 유지: 새 held-out 64개    # 새 held-out 64개 (학습 rng 는 1<<30 범위 무작위라 겹침 없음: 평가 시드는 env seed 로만 쓰임)
TAUS = (0.05, 0.10, 0.20)            # |LCG| 허용 한계 감도 (env 에 제약이 없어 정한 값이 아님, 감도 분석으로만 보고)
STACKS, TIERS = 4, 10


@lru_cache(None)
def load_lls(names=("VSLow1", "VSLow2", "VSLow3")):
    """데이터 등록부(registry 'stowage-benchmark')로 Vessel_S 적재 목록을 연다. exp-014 부터 쓴다(그 전 실험은 같은 경로의 BENCH 상수)."""
    sys.path.insert(0, str(Path.home() / "pww/claude/scripts"))   # pww 정본 pww_data(사용 기록을 data-used.jsonl 에 남긴다)
    from pww_data import resolve
    root = Path(resolve("stowage-benchmark"))
    return [parse_loadlist(root / "container_instances" / "Vessel_S" / f"{n}.txt") for n in names]


def configs():
    """기존 원고 16개 config (stage2/3/5 와 같은 값)."""
    out = []
    for lf in (0.30, 0.45, 0.625, 0.80, 0.95):
        out.append(dict(key=f"load_factor_axis/mc{round(lf * 320)}_ws2.0", bays=8, mc=round(lf * 320), ws=2.0, rb=None))
    for ws in (0.5, 1.0, 1.5, 3.0):
        out.append(dict(key=f"stability_axis/mc200_ws{ws}", bays=8, mc=200, ws=ws, rb=None))
    for b in (4, 12, 16, 21):
        mc = round(0.625 * b * STACKS * TIERS)
        out.append(dict(key=f"scale_axis/bays{b}_mc{mc}", bays=b, mc=mc, ws=2.0, rb=None))
    for rb in (1, 4, 6):
        out.append(dict(key=f"reefer_axis/bays8_reefer{rb}", bays=8, mc=200, ws=2.0, rb=rb))
    return out


# ---- 규칙 정책: podbin 대체 2종 (목표 베이 = POD mod bays 는 같고, 막혔을 때만 다르다) ----
def _target(env):
    return int(env._cur().pod) % env.max_bays


def act_podbin_near(env, mask, rng):
    """막히면 목표 베이에서 번호가 가장 가까운 가능 베이(동률은 낮은 번호)."""
    a = _target(env)
    if mask[a]:
        return a
    ok = np.flatnonzero(mask)
    return int(ok[np.argmin(np.abs(ok - a))])


def act_podbin_greedyfb(env, mask, rng):
    """막히면 greedy 와 같은 기준(최소 blocking, 다음 최대 여유)으로 고른다."""
    a = _target(env)
    return a if mask[a] else POLICIES["greedy"](env, mask, rng)


RULES = {"greedy": POLICIES["greedy"], "podbin": POLICIES["podbin"],
         "podbin_near": act_podbin_near, "podbin_greedyfb": act_podbin_greedyfb}


def episode(env, act_fn=None, model=None, seed=0):
    """한 에피소드의 전 KPI. 기존 baselines.rollout 과 같은 진행(seed=1000+s 로 reset)."""
    obs, _ = env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    R = 0.0
    while True:
        m = env.action_masks()
        if not m.any():
            a = 0
        elif model is not None:
            a, _ = model.predict(obs, action_masks=m, deterministic=True); a = int(a)
        else:
            a = act_fn(env.unwrapped, m, rng)
        obs, r, term, trunc, info = env.step(a)
        R += r
        if term or trunc:
            break
    placed = info["placed"] if "placed" in info else round(info["utilization"] * info["target"])
    tgt = info["target"]
    return dict(overstow=float(info["overstow"]), util=float(info["utilization"]), placed=int(placed),
                unplaced=int(tgt - placed), lcg=abs(float(info.get("lcg", 0.0))), ret=float(R),
                ov_per=float(info["overstow"]) / max(placed, 1), outcome=info.get("terminal_outcome", ""))


def run_cfg(cfg):
    import torch
    torch.set_num_threads(1)
    vessel = Vessel(f"VS_p0_{cfg['bays']}", cfg["bays"], STACKS, TIERS, 0.1, [])
    G.VESSEL, G.MC, G.LOADLISTS = vessel, cfg["mc"], load_lls(TRAIN_LISTS)
    lls = load_lls(EVAL_LISTS)   # 평가 env 전용

    def mk(seed):
        env = ContainerStowageEnv(vessel, lls, max_containers=cfg["mc"], reward_weights=RewardWeights(stability=cfg["ws"]),
                                  rotation="round_robin", seed=seed, reefer_bays=cfg["rb"])
        return ActionMasker(env, lambda e: e.action_masks())

    def ev(seeds, **kw):
        return [episode(mk(s), seed=1000 + s, **kw) for s in seeds]

    out = {"cfg": cfg, "rules": {}, "grpo": [], "ports_per_episode": []}
    for s in NEW_EVAL:   # 에피소드당 포트 수(심사 R2-4)
        e = mk(s).unwrapped; e.reset(seed=1000 + s)
        out["ports_per_episode"].append(len({c.pod for c in e.queue}))
    for name, fn in RULES.items():
        out["rules"][name] = {"old": ev(OLD_EVAL, act_fn=fn), "new": ev(NEW_EVAL, act_fn=fn)}
    for s in TRAIN_SEEDS:
        if cfg["rb"] is None:
            m = train_grpo("mlp", cfg["ws"], s, iters=8)
        else:
            m, _ = train_grpo_traced_reefer_aware("mlp", cfg["ws"], s, cfg["rb"], iters=8)
        out["grpo"].append({"old": ev(OLD_EVAL, model=m), "new": ev(NEW_EVAL, model=m)})
    return out


# ---- 통계 ----
def lex_key(d, tau=None):
    """사전식: 미적재 수 → (τ 있으면) |LCG|>τ 위반 → overstow. 작을수록 좋다."""
    return (d["unplaced"],) + ((int(d["lcg"] > tau),) if tau is not None else ()) + (d["overstow"],)


def grpo_seed_mean(runs, split):
    """eval 시드마다 GRPO 8모델 평균(원고와 같은 집계)."""
    n = len(runs[0][split])
    keys = runs[0][split][0].keys() - {"outcome"}
    return [{k: float(np.mean([r[split][i][k] for r in runs])) for k in keys} for i in range(n)]


def boot_ci(x, rng, B=5000):
    x = np.asarray(x, float)
    meds = np.median(x[rng.integers(0, len(x), (B, len(x)))], axis=1)
    return [float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))]


def holm(ps):
    idx = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for r, i in enumerate(idx):
        run = max(run, min(1.0, (m - r) * ps[i])); adj[i] = run
    return adj.tolist()


def compare(g, b, rng):
    """GRPO(시드 평균) vs 규칙, 시드 쌍 비교. 차이 = GRPO − 규칙."""
    from scipy.stats import wilcoxon, binomtest
    res = {}
    for k in ("overstow", "ov_per", "unplaced", "lcg", "ret"):
        d = np.array([x[k] - y[k] for x, y in zip(g, b)])
        p = 1.0 if np.all(d == 0) else float(wilcoxon(d).pvalue)
        res[k] = {"median_diff": float(np.median(d)), "ci95": boot_ci(d, rng), "p": p}
    for tau in (None,) + TAUS:
        w = sum(lex_key(x, tau) < lex_key(y, tau) for x, y in zip(g, b))
        l = sum(lex_key(x, tau) > lex_key(y, tau) for x, y in zip(g, b))
        p = float(binomtest(w, w + l).pvalue) if w + l else 1.0
        res[f"lex_tau{tau}"] = {"grpo_wins": int(w), "rule_wins": int(l), "ties": len(g) - w - l, "p_sign": p}
    return res


def summarize(raw):
    rng = np.random.default_rng(0)
    pts, fam = {}, {}
    for r in raw:
        key = r["cfg"]["key"]; g = grpo_seed_mean(r["grpo"], "new")
        P = {"cfg": r["cfg"], "ports_per_episode": [int(np.min(r["ports_per_episode"])), int(np.max(r["ports_per_episode"]))],
             "means": {"grpo": {k: float(np.mean([x[k] for x in g])) for k in g[0]}},
             "full_load_rate": {"grpo": float(np.mean([x["unplaced"] == 0 for run in r["grpo"] for x in run["new"]]))},
             "per_model_overstow_mean": [float(np.mean([x["overstow"] for x in run["new"]])) for run in r["grpo"]],
             "vs": {}}
        for name, rr in r["rules"].items():
            b = rr["new"]
            P["means"][name] = {k: float(np.mean([x[k] for x in b])) for k in g[0]}
            P["full_load_rate"][name] = float(np.mean([x["unplaced"] == 0 for x in b]))
            P["vs"][name] = compare(g, b, rng)
            for k, v in P["vs"][name].items():
                fam.setdefault((name, k), []).append((key, v["p"] if "p" in v else v["p_sign"]))
        # 재현 확인: 기존 eval 시드 8-15 평균 overstow (원고 Table 1 값과 대조)
        go = grpo_seed_mean(r["grpo"], "old")
        P["repro_old_eval_overstow"] = {"grpo": float(np.mean([x["overstow"] for x in go])),
                                        **{n: float(np.mean([x["overstow"] for x in rr["old"]])) for n, rr in r["rules"].items()}}
        pts[key] = P
    for (name, k), lst in fam.items():   # Holm: 비교 규칙·지표마다 16 config 가족
        adj = holm([p for _, p in lst])
        for (key, _), a in zip(lst, adj):
            pts[key]["vs"][name][k]["p_holm"] = a
    return pts


def selftest():
    assert lex_key({"unplaced": 0, "lcg": 0.5, "overstow": 99}) < lex_key({"unplaced": 1, "lcg": 0.0, "overstow": 0})
    assert lex_key({"unplaced": 0, "lcg": 0.05, "overstow": 9}, 0.1) < lex_key({"unplaced": 0, "lcg": 0.3, "overstow": 1}, 0.1)
    assert holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]

    class E:  # 목표 3 이 막히면 near=2(동률 2·4 중 낮은 번호)
        max_bays = 8
        def _cur(self):
            return type("C", (), {"pod": 3})()
    m = np.array([0, 0, 1, 0, 1, 0, 0, 1], bool)
    assert act_podbin_near(E(), m, None) == 2
    print("selftest ok")


def main():
    if "--selftest" in sys.argv:
        return selftest()
    rd = os.environ.get("PWW_RESULT_DIR")
    if not rd:
        raise SystemExit("PWW_RESULT_DIR not set (Iron Law 2)")
    rd = Path(rd); rd.mkdir(parents=True, exist_ok=True)
    cfgs = configs()
    if "--smoke" in sys.argv:
        cfgs = cfgs[:1]
    with Pool(min(len(cfgs), 16)) as pool:
        raw = pool.map(run_cfg, cfgs)
    (rd / "raw.json").write_text(json.dumps(raw))
    pts = summarize(raw)
    (rd / "metrics.json").write_text(json.dumps({"protocol": "P0 lexicographic (unplaced > |LCG|>tau > overstow)",
                                                 "eval_seeds_new": list(NEW_EVAL), "taus": TAUS, "points": pts}, indent=1))
    print(f"저장: {rd}/metrics.json ({len(pts)} configs)")


if __name__ == "__main__":
    main()

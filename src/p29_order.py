# PWW-DISCLOSURE: 환경이 화물을 양하항 오름차순으로 싣는 것을 보고 만든 진단이다. 등록: paper/targets/prereg-exp-031d.md
"""exp-031d: 항구 안의 적재 순서(asc·desc·rand)와 남은 화물 정보(tight·counts·known)가 비용에 주는 몫을 잰다.

usage: p29_order.py [--smoke] | selftest
"""
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p27_lookahead as P  # noqa: E402

SEEDS, M, ORDERS, ARMS = range(930000, 930064), 16, {"asc": 1, "desc": -1, "rand": 0}, ("tight", "counts", "known")
SEED = 0


def shuffle(q, port, order, rng):
    """선적항 → 순서 규칙 → 무작위 순으로 늘어놓은 색인."""
    return np.lexsort((rng.random(len(q)), ORDERS[order] * q[:, 0], port))


def sail(q, port, pos, reef, order, arm, rng):
    S, n = P.P24.Batch(pos, reef), len(q)
    for t in range(n):
        c = q[t][None]; ok, _, _, k = S.look(c); a = int(k.argmin())
        if arm != "tight" and t < n - 1 and ok.sum() > 1:
            f = q[t + 1:]
            F = np.stack([f] if arm == "known" else [f[shuffle(f, port[t + 1:], order, rng)] for _ in range(M)])
            cand = np.r_[a, [b for b in np.flatnonzero(ok[0]) if b != a]]      # tight 의 수가 먼저라 동률이면 그대로 둔다
            sim = S.repeat(len(cand) * len(F))
            sim.step(np.repeat(c, len(sim.h), 0), np.repeat(cand, len(F)))
            for x in np.tile(F, (len(cand), 1, 1)).swapaxes(0, 1):
                sim.step(x)
            a = int(cand[(P.W_UNPL * sim.unpl + sim.over).reshape(len(cand), -1).mean(1).argmin()])
        S.step(c, np.array([a]))
    return int(S.over[0]), int(S.unpl[0])


def job(a):
    mc, s = a
    q, port, pos, reef = P.voyage(P.TRAIN, mc, s)
    out = {}
    for order in ORDERS:
        i = np.arange(len(q)) if order == "asc" else shuffle(q, port, order, np.random.default_rng([SEED, s]))
        for arm in ARMS:
            out[f"{order}_{arm}"] = sail(q[i], port[i], pos, reef, order, arm, np.random.default_rng([SEED, s, 1]))
    return mc, s, out


def summary(raw):
    m, rng = {}, np.random.default_rng(SEED)
    for mc in sorted({r[0] for r in raw}):
        A = {k: np.array([r[2][k] for r in raw if r[0] == mc], float) for k in raw[0][2]}
        cost = {k: a @ (1, P.W_UNPL) for k, a in A.items()}
        i = rng.integers(0, len(cost["asc_tight"]), (5000, len(cost["asc_tight"])))
        ci = lambda x: [float(v) for v in np.percentile(x, [2.5, 97.5])]
        for k, a in A.items():
            m[f"O_{k}_mc{mc}_overstow"], m[f"O_{k}_mc{mc}_unplaced"] = map(float, a.mean(0))
            m[f"O_{k}_mc{mc}_cost"] = float(cost[k].mean())
        for o in ("desc", "rand"):
            x, y = A[f"{o}_tight"][:, 0], A["asc_tight"][:, 0]
            m[f"O_{o}_mc{mc}_tight_overstow_cut"] = float(1 - x.mean() / y.mean())
            m[f"O_{o}_mc{mc}_tight_overstow_cut_ci95"] = ci(1 - x[i].mean(1) / y[i].mean(1))
        for o in ORDERS:
            for arm in ARMS[1:]:
                d = cost[f"{o}_tight"] - cost[f"{o}_{arm}"]
                m[f"O_{o}_{arm}_mc{mc}_cost_gain"], m[f"O_{o}_{arm}_mc{mc}_cost_gain_ci95"] = float(d.mean()), ci(d[i].mean(1))
    return m


def selftest():
    q, port, pos, reef = P.voyage(P.TRAIN, 144, 0)
    assert (np.lexsort((q[:, 0], port)) == np.arange(len(q))).all(), "환경의 큐는 (선적항, 양하항) 오름차순이다"
    for o in ORDERS:
        i = shuffle(q, port, o, np.random.default_rng(0))
        assert sorted(i) == list(range(len(q))) and (np.diff(port[i]) >= 0).all()
        assert (np.diff(port[i] * 100 + ORDERS[o] * q[i, 0]) >= 0).all()
    for arm, kw in (("tight", {}), ("known", dict(search=True))):
        r = P.sail(P.TRAIN, 144, 0, None, **kw)
        x = sail(q, port, pos, reef, "asc", arm, None)
        assert x == (r["overstow"], r["unplaced"]), (arm, x, r)
    raw = [(144, s, {f"{o}_{a}": (4, 1) if o == "asc" and a == "tight" else (1, 1) for o in ORDERS for a in ARMS}) for s in range(4)]
    m = summary(raw)
    assert m["O_desc_mc144_tight_overstow_cut"] == .75 and m["O_asc_known_mc144_cost_gain_ci95"] == [3., 3.] and m["O_asc_tight_mc144_cost"] == 24
    print("selftest ok")


if __name__ == "__main__":
    if "selftest" in sys.argv:
        selftest(); sys.exit()
    rd = Path(os.environ["PWW_RESULT_DIR"])
    with Pool(P.PROCS) as p:
        raw = p.map(job, [(mc, s) for mc in P.P24.LOADS[::-1] for s in ((0, 1) if "--smoke" in sys.argv else SEEDS)], chunksize=1)
    (rd / "raw.json").write_text(json.dumps(raw))
    (rd / "metrics.json").write_text(json.dumps(dict(summary(raw), sota_axes_na="학습 없는 원인 진단. 학습용 항차"), indent=1))

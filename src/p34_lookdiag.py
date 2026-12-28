# PWW-DISCLOSURE: exp-039p 에서 내다보기가 규칙보다 나빴던 원인을 재는 진단이다. 개발 시드만 쓰고 주장 근거로 쓰지 않는다. 등록: paper/targets/prereg-exp-041d.md
"""exp-041d: 내다보기의 열세가 유한한 표본의 잡음 때문인지 잰다(학습 없음).

usage: p34_lookdiag.py [--smoke] | selftest
"""
import json
import os
import sys
from itertools import islice
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p31_giveorder as G  # noqa: E402

MC, ORDER, RULE, N, FIRST = 184, "rand", "soft", 64, 930000
ARMS = {"soft": (0, 0.), "look4": (4, 0.), "look16": (16, 0.), "look64": (64, 0.), "gate16": (16, 2.), "gate64": (64, 2.)}   # 표본 수, 표준오차의 몇 배


def sail(q, port, pos, reef, M, z, rng):
    """p31.sail 의 counts 에 표본 수 M 과 문턱 z 를 더한 것. z=0, M=16 이면 p31 과 같은 결과(자체 점검)."""
    S, n = G.Ship(pos, reef, RULE, (q[:, 1] * q[:, 2]).sum()), len(q)
    for t in range(n):
        c = q[t][None]; ok, _, _, k = S.look(c); a = int(k.argmin())
        if M and t < n - 1 and ok.sum() > 1:
            f = q[t + 1:]
            F = np.stack([f[G.O.shuffle(f, port[t + 1:], ORDER, rng)] for _ in range(M)])

            def ahead(cand):
                sim = S.repeat(len(cand) * M)
                sim.step(np.repeat(c, len(sim.h), 0), np.repeat(cand, M))
                for x in np.tile(F, (len(cand), 1, 1)).swapaxes(0, 1):
                    sim.step(x)
                return G.cost(sim).reshape(len(cand), M) - G.cost(S)[0]

            base = ahead(np.array([a]))
            if base.mean() > 0:         # 규칙의 앞날 비용이 0 이면 더 줄일 수 없다(p31 의 계산 절감과 같음)
                cand = np.array([b for b in np.flatnonzero(ok[0]) if b != a])
                gain = base - ahead(cand)           # 같은 표본끼리 짝지은 이득
                mean = gain.mean(1); i = int(mean.argmax())
                if mean[i] > z * gain[i].std(ddof=1) / M ** .5 and mean[i] > 0:
                    a = int(cand[i])
        S.step(c, np.array([a]))
    return int(S.over[0]), int(S.unpl[0]), float(abs(S.mom[0, 0] / S.mom[0, 1]))


def job(s):
    x = G.load(MC, s, ORDER)
    return s, {k: sail(*x, M, z, np.random.default_rng([G.O.SEED, s, 1])) for k, (M, z) in ARMS.items()}


def summary(raw):
    A = {k: np.array([r[1][k] for r in raw], float) for k in ARMS}
    C = {k: a[:, :2] @ (1, G.P.W_UNPL) for k, a in A.items()}
    n = len(raw); i, m = np.random.default_rng(G.O.SEED).integers(0, n, (5000, n)), {}
    for k, a in A.items():
        m[f"{k}_overstow"], m[f"{k}_unplaced"], m[f"{k}_lcg"], m[f"{k}_cost"] = *map(float, a.mean(0)), float(C[k].mean())
    for a, b in [("look4", "look16"), ("look16", "look64"), ("look16", "gate16"), *(("soft", k) for k in ARMS if k != "soft")]:
        d = C[a] - C[b]
        m[f"{a}_minus_{b}"], m[f"{a}_minus_{b}_ci"] = float(d.mean()), [float(v) for v in np.percentile(d[i].mean(1), [2.5, 97.5])]
    m["noise_cause"] = int(m["look16_minus_look64_ci"][0] > 0) + int(m["look16_minus_gate16_ci"][0] > 0)   # 2: 원인, 1: 일부, 0: 미확인
    return m


def selftest():
    x = G.load(144, 0, ORDER); rng = lambda: np.random.default_rng(3)
    assert sail(*x, 0, 0., rng())[:2] == G.sail(*x, ORDER, RULE)[:2]
    x = G.load(MC, 930000, ORDER)
    assert sail(*x, 16, 0., rng())[:2] == G.sail(*x, ORDER, RULE, "counts", rng())[:2]
    assert sail(*x, 4, 1e9, rng()) == sail(*x, 0, 0., rng()), "문턱이 끝없이 크면 규칙과 같다"
    raw = [(s, {k: (9 if k == "look16" else 1, 0, .1) for k in ARMS}) for s in range(4)]
    assert summary(raw)["noise_cause"] == 2 and summary(raw)["soft_minus_look16"] == -8
    print("selftest ok")


if __name__ == "__main__":
    if "selftest" in sys.argv:
        selftest(); sys.exit()
    n = 2 if "--smoke" in sys.argv else N
    seeds = list(islice((s for s in range(FIRST, FIRST + 6 * N) if G.fits((MC, s))), n))
    assert len(seeds) == n
    with Pool(int(os.environ.get("P34_PROCS", 12))) as p:
        raw = p.map(job, seeds, chunksize=1)
    rd = Path(os.environ["PWW_RESULT_DIR"])
    (rd / "raw.json").write_text(json.dumps(raw))
    (rd / "metrics.json").write_text(json.dumps(dict(summary(raw), dropped=seeds[-1] - FIRST + 1 - n, sota_axes_na="학습 없는 원인 진단. 개발 시드"), indent=1))

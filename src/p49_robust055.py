# PWW-DISCLOSURE: exp-055 의 결과와 심사 지적(paper/reviews/ai-verify/20261230-165613)을 본 뒤 한 사후 분석이다. 판정에 쓰지 않는다.
"""exp-056: exp-055 의 raw.json 만 읽어 심사가 요구한 사후 민감도를 낸다. 새 모의는 하지 않는다.

내는 것: 비용 가중치 9조합(조합마다 가장 싼 규칙을 다시 고른다), 9묶음 t 구간(95·99%), 묶음을 하나씩 뺀 범위, 선박별 값.
usage: p49_robust055.py | selftest
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

import p48_confirm as K
from p45_tint import tci

RAW = Path(__file__).resolve().parents[1] / "result/exp-055-dtu-confirm/raw.json"
MC, RULES = 184, K.X.RULES


def arrays(raw, c):
    """팔 → 묶음 × 적재율 × 항차 × (미적재, overstow, |무게중심|)."""
    t = {(j["arm"], j["name"], j["i"]): j["out"][:3] for j in raw if j["cond"] == c}; n = 1 + max(i for _, _, i in t)
    return {k: np.array([[[t[k, f"{v}_{p}_0_{u}_2", i] for i in range(n)] for u in K.FILL] for v, p in K.GROUPS], float) for k in K.ARMS}


def analyse(raw):
    m, rng, G = {}, np.random.default_rng(0), len(K.GROUPS)
    for c in K.CONDS:
        A = arrays(raw, c); n = A["gate"].shape[2]
        draws = [(rng.integers(0, G, G), rng.integers(0, 3, (G, 3)), rng.integers(0, n, (G, 3, n))) for _ in range(K.X.BOOT)]
        ci = lambda D: np.percentile([K.pick_mean(D, d) for d in draws], K.CI).tolist()
        for u in (1, 20, 100):
            for l in (0, 2, 10):
                C = {k: a @ (u, 1., l * MC) for k, a in A.items()}; best = min(RULES, key=lambda r: C[r].mean())
                for key, o in (("solve", best), ("noise", "ungated")):
                    D = C[o] - C["gate"]; q = f"{c}_{key}_wu{u}_wl{l}"; m |= {q: float(D.mean()), f"{q}_ci": ci(D), f"{q}_groups": int((D.mean((1, 2)) > 0).sum())}
                m[f"{c}_solve_wu{u}_wl{l}_rule"] = RULES.index(best)
        for key, o in (("solve", min(RULES, key=lambda r: (A[r] @ (20, 1., 2 * MC)).mean())), ("noise", "ungated")):
            for part, w in (("C", (20, 1., 2 * MC)), ("core", (20, 1., 0.))):
                by = ((A[o] - A["gate"]) @ w).mean((1, 2)); q = f"{c}_{key}_{part}"; drop = [np.delete(by, i).mean() for i in range(G)]
                m |= {f"{q}_t95": tci(by, .95), f"{q}_t99": tci(by, .99), f"{q}_drop_min": float(min(drop)), f"{q}_drop_max": float(max(drop))}
                m |= {f"{q}_{v}": float(np.mean([b for b, (x, _) in zip(by, K.GROUPS) if x == v])) for v in "SML"}
    return m


def selftest():
    keep, K.X.BOOT = K.X.BOOT, 50; val = {"gate": 1, "ungated": 3, "keep": 6, "soft": 5}; bal = {"keep": 0., "soft": .01}      # soft 는 재취급이 적고 무게중심이 나쁘다
    raw = [dict(cond=c, name=f"{v}_{p}_0_{u}_2", i=i, arm=k, out=[0, val.get(k, 30), bal.get(k, 0.), 0]) for c in K.CONDS for v, p in K.GROUPS for u in K.FILL for i in range(2) for k in K.ARMS]
    m = analyse(raw); K.X.BOOT = keep
    assert RULES[m["rand184_solve_wu20_wl0_rule"]] == "soft" and RULES[m["rand184_solve_wu20_wl2_rule"]] == "keep"       # 가중치에 따라 가장 싼 규칙이 바뀐다
    assert m["rand184_solve_wu20_wl0"] == 4 and m["rand184_solve_wu20_wl2"] == 5 and m["late184_noise_C_t95"] == [2, 2] and m["late184_noise_C_drop_min"] == m["late184_noise_C_S"] == 2
    print("selftest ok")


def main():
    m, old = analyse(json.loads(RAW.read_text())), json.loads((RAW.parent / "metrics.json").read_text())
    for c, k in K.TESTS:       # 가중치를 바꾸지 않은 값은 exp-055 의 값과 같아야 한다
        assert abs(m[f"{c}_{k}_wu20_wl2"] - old[f"{c}_{k}"]) < 1e-9
    (Path(os.environ["PWW_RESULT_DIR"]) / "metrics.json").write_text(json.dumps(m | {"sota_axes_na": "exp-055 의 사후 민감도. 새 비교가 아니다"}, indent=1)); print("done")


if __name__ == "__main__":
    selftest() if sys.argv[1:] == ["selftest"] else main()

# PWW-DISCLOSURE: exp-044 의 결과와 심사 지적(paper/reviews/ai-verify/20261226-020156)을 본 뒤 한 사후 분석이다. 판정에 쓰지 않는다.
"""exp-045: exp-044 의 raw.json 만 읽어 심사가 요구한 사후 민감도를 낸다. 새 모의는 하지 않는다.

내는 것: 성분 기여, 목록 단위 t 구간(99%), 목록을 하나 뺀 값, 비용 가중치 9조합, 항차별 악화 비율, 학습 시드별 learned.
usage: p38_robust044.py | selftest
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy import stats

RAW = Path(__file__).resolve().parents[1] / "result/exp-044-confirm/raw.json"
MC = {"rand144": 144, "rand184": 184, "desc184": 184, "late184": 184}
PAIRS = [(c, "rule", "solve") for c in MC] + [("rand184", "ungated", "threshold")]      # 등록한 판정 5개
W_UNPL, W_LCG, BOOT = 20., 2., 5000


def arr(raw, cond, arm, names, n, seed=None):
    """목록 × 항차 × (미적재, overstow, |무게중심|). 학습 시드는 seed 를 주지 않으면 평균."""
    d = {}
    for j in raw:
        if (j["cond"], j["arm"]) == (cond, arm) and seed in (None, j["seed"]):
            d.setdefault((j["name"], j["i"]), []).append(j["out"][:3])
    return np.array([[np.mean(d[x, i], 0) for i in range(n)] for x in names])


def boot(D, rng):
    """목록 → 항차로 묶은 재표집 99% 구간."""
    L, n = D.shape
    return np.percentile([D[rng.integers(0, L, L)[:, None], rng.integers(0, n, (L, n))].mean() for _ in range(BOOT)], (.5, 99.5)).tolist()


def tci(by):
    """목록 평균을 표본 하나로 본 t 99% 구간."""
    h = stats.t.ppf(.995, len(by) - 1) * by.std(ddof=1) / len(by) ** .5
    return [float(by.mean() - h), float(by.mean() + h)]


def analyse(raw, names, n):
    m, rng = {}, np.random.default_rng(0)
    for c, a, k in PAIRS:
        d, key = arr(raw, c, a, names, n) - arr(raw, c, "solution", names, n), f"{c}_{k}"; w = np.array([W_UNPL, 1., W_LCG * MC[c]])
        D = d @ w; m |= {f"{key}_part_{q}": float(x) for q, x in zip(("unplaced", "overstow", "lcg"), d.mean((0, 1)) * w)}
        m |= {f"{key}_t99": tci(D.mean(1)), f"{key}_worse_share": float((D < 0).mean())}
        for i, x in enumerate(names):
            r = np.delete(D, i, 0); m |= {f"{key}_drop_{x}": float(r.mean()), f"{key}_drop_{x}_ci": boot(r, rng)}
        for u in (1, 20, 100):
            for l in (0, 2, 10):
                r = d @ (u, 1., l * MC[c]); m |= {f"{key}_wu{u}_wl{l}": float(r.mean()), f"{key}_wu{u}_wl{l}_ci": boot(r, rng)}
    for c in dict.fromkeys(j["cond"] for j in raw if j["arm"] == "gate_policy"):
        w = np.array([W_UNPL, 1., W_LCG * MC[c]]); s = arr(raw, c, "solution", names, n) @ w
        m |= {f"{c}_learned_seed{q}": float((arr(raw, c, "gate_policy", names, n, q) @ w - s).mean()) for q in sorted({j["seed"] for j in raw if j["arm"] == "gate_policy"})}
    return m


def selftest():
    names = ("a", "b", "c"); raw = []
    for c in MC:
        for x, g in zip(names, (1, 2, 3)):
            for i in range(4):
                for arm, o in (("rule", 10 + g), ("ungated", 5), ("solution", 10)):
                    raw.append(dict(cond=c, name=x, i=i, arm=arm, seed=0, out=[0, o, 0., 0.]))
    raw += [dict(cond="rand144", name=x, i=i, arm="gate_policy", seed=s, out=[0, 10 + s, 0., 0.]) for x in names for i in range(4) for s in (0, 1)]
    m = analyse(raw, names, 4)
    assert m["rand144_solve_part_overstow"] == 2 and m["rand144_solve_part_lcg"] == 0 and m["rand144_solve_drop_a"] == 2.5
    h = 9.9248432 / 3 ** .5; assert np.allclose(m["rand144_solve_t99"], [2 - h, 2 + h], atol=1e-5)      # 자유도 2 의 t 99.5% 분위수
    assert m["rand184_threshold_worse_share"] == 1 and m["rand184_solve_worse_share"] == 0
    assert (m["rand144_learned_seed0"], m["rand144_learned_seed1"]) == (0, 1)
    print("selftest ok")


def main():
    raw = json.loads(RAW.read_text()); names = tuple(dict.fromkeys(j["name"] for j in raw)); m = analyse(raw, names, 1 + max(j["i"] for j in raw))
    old = json.loads((RAW.parent / "metrics.json").read_text())
    for c, _, k in PAIRS:       # 가중치를 바꾸지 않은 값은 exp-044 의 값과 같아야 한다
        assert abs(m[f"{c}_{k}_wu20_wl2"] - old[f"{c}_{k}"]) < 1e-9
        assert abs(sum(m[f"{c}_{k}_part_{q}"] for q in ("unplaced", "overstow", "lcg")) - old[f"{c}_{k}"]) < 1e-9
    (Path(os.environ["PWW_RESULT_DIR"]) / "metrics.json").write_text(json.dumps(m | {"sota_axes_na": "exp-044 의 사후 민감도. 새 비교가 아니다"}, indent=1))


if __name__ == "__main__":
    selftest() if "selftest" in sys.argv else main()

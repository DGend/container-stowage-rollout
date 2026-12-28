# PWW-DISCLOSURE: exp-046 의 결과와 심사 지적(paper/reviews/ai-verify/20261226-122618)을 본 뒤 한 사후 분석이다. 판정에 쓰지 않는다.
"""exp-047: exp-046 의 raw.json 만 읽어 심사가 요구한 사후 민감도를 낸다. 새 모의는 하지 않는다.

내는 것: 목록 단위 t 구간(95%, 99.375%), 목록을 하나 뺀 값, 성분 기여, 비용 가중치 9조합, 항차별 악화 비율, soft 기준 차이, 표본 256 비교.
usage: p40_robust046.py | selftest
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy import stats

RAW = Path(__file__).resolve().parents[1] / "result/exp-046-scale/raw.json"
OUT = 10                                     # out: 미적재, overstow, |무게중심|, ..., 8 약한 이탈의 이득, 9 강한 이탈의 이득
STRONG, WEAK = 9, 8
W_UNPL, W_LCG, BOOT, LEVELS = 20., 2., 5000, {"95": .05, "99375": .05 / 8}
# 비용 차이 = 앞 팔 - 뒤 팔. 앞 5개가 등록한 비교이고 나머지는 심사가 요구한 사후 비교다
COST = {"rand16x4_solve": ("rand16x4", "rule", "solution"), "late16x4_solve": ("late16x4", "rule", "solution"),
        "rand16x4_threshold": ("rand16x4", "ungated", "solution"), "rand4x8_threshold": ("rand4x8", "ungated", "solution"),
        "rand8x4_which": ("rand8x4", "veto", "solution"),
        "rand8x4_solve": ("rand8x4", "rule", "solution"), "rand8x4_threshold": ("rand8x4", "ungated", "solution"),
        "rand16x4_soft": ("rand16x4", "soft", "solution"), "late16x4_soft": ("late16x4", "soft", "solution"),
        "rand8x4_ungated256_vs_solution64": ("rand8x4", "ungated256", "solution"),
        "rand8x4_threshold256": ("rand8x4", "ungated256", "solution256")}


def load(raw):
    """(칸, 팔) → 목록 × 항차 × out. 목록·항차가 하나라도 비면 KeyError 로 멈춘다. 하한 행(bound)은 out 의 뜻이 달라 뺀다."""
    names = tuple(dict.fromkeys(j["name"] for j in raw)); n = 1 + max(j["i"] for j in raw); T = {}
    for j in raw:
        if j["arm"] != "bound":
            k = (j["name"], j["i"]); d = T.setdefault((j["cell"], j["arm"]), {}); assert k not in d, k; d[k] = j["out"][:OUT]
    return names, {k: np.array([[d[x, i] for i in range(n)] for x in names], float) for k, d in T.items()}, {j["cell"]: j["n"] for j in raw}


def boot(D, rng, a=.05 / 8):
    """목록 → 항차로 묶은 재표집 구간."""
    L, n = D.shape
    m = [D[rng.integers(0, L, L)[:, None], rng.integers(0, n, (L, n))].mean() for _ in range(BOOT)]
    return np.percentile(m, (100 * a / 2, 100 - 100 * a / 2)).tolist()


def spread(key, D, names, rng):
    """목록 6개를 표본으로 본 불확실성: 평균, 재표집 구간, t 구간, 목록별 값, 하나 뺀 값, 음수 항차 비율."""
    by = D.mean(1); se = by.std(ddof=1) / len(by) ** .5
    m = {key: float(D.mean()), f"{key}_ci": boot(D, rng), f"{key}_worse_share": float((D < 0).mean())}
    for q, a in LEVELS.items():
        h = stats.t.ppf(1 - a / 2, len(by) - 1) * se; m[f"{key}_t{q}"] = [float(by.mean() - h), float(by.mean() + h)]
    for i, x in enumerate(names):
        m |= {f"{key}_list_{x}": float(by[i]), f"{key}_drop_{x}": float(np.delete(by, i).mean())}
    return m


def analyse(raw):
    names, T, mc = load(raw); m, rng, gap = {}, np.random.default_rng(0), {}
    for key, (c, a, b) in COST.items():
        d = T[c, a][..., :3] - T[c, b][..., :3]; w = np.array([W_UNPL, 1., W_LCG * mc[c]]); gap[key] = d @ w
        m |= spread(key, gap[key], names, rng) | {f"{key}_part_{q}": float(x) for q, x in zip(("unplaced", "overstow", "lcg"), d.mean((0, 1)) * w)}
        for u in (1, 20, 100):
            for l in (0, 2, 10):
                r = d @ (u, 1., l * mc[c]); k = f"{key}_wu{u}_wl{l}"; m |= {k: float(r.mean()), f"{k}_ci": boot(r, rng)}
    late = (T["late16x4", "ungated"][..., :3] - T["late16x4", "solution"][..., :3]) @ (W_UNPL, 1., W_LCG * mc["late16x4"])
    for key, D in {"rand8x4_displaced": T["rand8x4", "solution"][..., STRONG] - T["rand8x4", "ungated"][..., STRONG],
                   "rand8x4_noise16": -T["rand8x4", "ungated16"][..., WEAK],
                   "rand_late16x4_threshold": gap["rand16x4_threshold"] - late}.items():
        m |= spread(key, D, names, rng)
    return m


def selftest():
    names, raw = ("a", "b", "c"), []
    arms = {(c, a) for c, *p in COST.values() for a in p} | {("late16x4", "ungated"), ("rand8x4", "ungated16")}
    for c, a in sorted(arms):
        for x, g in zip(names, (1, 2, 3)):
            for i in range(4):
                o = [0.] * 11; o[1] = 10. + g if a == "rule" else 10.; o[WEAK] = -g; o[STRONG] = 5. if a == "solution" else 1.
                raw.append(dict(cell=c, name=x, i=i, arm=a, n=100, out=o))
    raw.append(dict(cell="rand8x4", name="a", i=0, arm="bound", n=100, out=[0]))
    m = analyse(raw)
    assert m["rand16x4_solve"] == m["rand16x4_solve_part_overstow"] == 2 and m["rand16x4_solve_part_lcg"] == 0
    assert m["rand16x4_solve_drop_a"] == 2.5 and m["rand16x4_solve_list_c"] == 3 and m["rand16x4_solve_worse_share"] == 0
    h = 4.3026527 / 3 ** .5; assert np.allclose(m["rand16x4_solve_t95"], [2 - h, 2 + h], atol=1e-5)      # 자유도 2 의 t 97.5% 분위수
    assert m["rand8x4_displaced"] == 4 and m["rand8x4_noise16"] == 2 and m["rand_late16x4_threshold"] == 0
    try: load(raw[1:]); raise SystemExit("빠진 항차를 놓쳤다")
    except KeyError: print("selftest ok")


def main():
    m = analyse(json.loads(RAW.read_text())); old = json.loads((RAW.parent / "metrics.json").read_text())
    for k in ("rand16x4_solve", "late16x4_solve", "rand16x4_threshold", "rand4x8_threshold", "rand8x4_which",
              "rand8x4_displaced", "rand8x4_noise16", "rand_late16x4_threshold"):      # 등록한 8개의 평균은 exp-046 과 같아야 한다
        assert abs(m[k] - old[k]) < 1e-9, k
    for k in COST:
        assert abs(sum(m[f"{k}_part_{q}"] for q in ("unplaced", "overstow", "lcg")) - m[k]) < 1e-9 and abs(m[f"{k}_wu20_wl2"] - m[k]) < 1e-9
    (Path(os.environ["PWW_RESULT_DIR"]) / "metrics.json").write_text(json.dumps(m | {"sota_axes_na": "exp-046 의 사후 민감도. 새 비교가 아니다"}, indent=1))


if __name__ == "__main__":
    selftest() if "selftest" in sys.argv else main()

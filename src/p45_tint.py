# PWW-DISCLOSURE: 모의 심사(20261227-180415-core)가 요구한 사후 집계다. 저장된 목록별 차이만 읽고 새 모의는 하지 않는다. 판정에 쓰지 않는다.
"""exp-052: 원고가 드는 모든 비교에 같은 규칙의 목록 단위 t 구간을 붙인다. 95% 와 99% 를 함께 낸다(한쪽만 고르지 않기 위해).

usage: p45_tint.py | selftest
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy import stats

RES = Path(__file__).resolve().parents[1] / "result"
LISTS = ("VMLow2", "VMMed2", "VLLow2", "VLLow3", "VLMed2", "VLMed3")
FIRST = ("rand144", "rand184", "desc184", "late184")
CELLS = ("rand4x4", "rand8x4", "rand16x4", "late4x4", "late8x4", "late16x4", "rand4x8", "rand16x2", "rand2x4")
# 실험 폴더: 비교 이름들. 2×4 의 규칙 대비 이득은 규칙을 고친 exp-050 의 값을 쓴다
WANT = {"exp-044-confirm": [f"{c}_{k}" for c in FIRST for k in ("solve", "threshold")],
        "exp-046-scale": [f"{c}_{k}" for c in CELLS for k in ("solve", "threshold") if (c, k) != ("rand2x4", "solve")] + ["rand8x4_which"],
        "exp-048-samples": ["rand8x4_at64", "rand16x4_at64", "rand8x4_at256", "rand8x4_quarter", "rand16x4_quarter"],
        "exp-050-rule2x4": ["rand2x4_solve"]}


def tci(by, level):
    """목록 평균을 표본 하나로 본 t 구간."""
    h = stats.t.ppf((1 + level) / 2, len(by) - 1) * by.std(ddof=1) / len(by) ** .5
    return [float(by.mean() - h), float(by.mean() + h)]


def main():
    m = {}
    for e, keys in WANT.items():
        d = json.loads((RES / e / "metrics.json").read_text())
        for k in keys:
            by = np.array([d[f"{k}_{x}"] for x in LISTS]); assert abs(by.mean() - d[k]) < 1e-9       # 목록마다 항차 수가 같아 평균이 저장된 차이와 같다
            t = f"{e[4:7]}_{k}"; m |= {t: d[k], f"{t}_t95": tci(by, .95), f"{t}_t99": tci(by, .99), f"{t}_lists_better": int((by > 0).sum())}
            m |= {f"{t}_above0_{q}": int(m[f"{t}_t{q}"][0] > 0) for q in (95, 99)}
    for q in (95, 99):
        m |= {f"n_{k}_above0_{q}": sum(v for x, v in m.items() if x.endswith(f"_{k}_above0_{q}")) for k in ("solve", "threshold")}
    m["sota_axes_na"] = "저장된 차이의 구간만 다시 낸다"
    (Path(os.environ["PWW_RESULT_DIR"]) / "metrics.json").write_text(json.dumps(m, indent=1)); print({k: v for k, v in m.items() if k[:2] == "n_"})


def selftest():
    """exp-045·047 이 따로 낸 t 구간과 같다."""
    for e, k, src, q in (("exp-044-confirm", "rand184_solve", "exp-045-robust044", 99), ("exp-046-scale", "rand16x4_threshold", "exp-047-robust046", 95)):
        d, o = (json.loads((RES / x / "metrics.json").read_text()) for x in (e, src)); by = np.array([d[f"{k}_{x}"] for x in LISTS])
        assert np.allclose(tci(by, q / 100), o[f"{k}_t{q}"])
    print("selftest ok")


if __name__ == "__main__":
    selftest() if sys.argv[1:] == ["selftest"] else main()

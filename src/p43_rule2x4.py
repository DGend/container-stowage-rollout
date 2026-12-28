# PWW-DISCLOSURE: exp-046 의 결과와 원고 검수(paper/audit/manuscript-20261227-004337.json C1)를 본 뒤 만든 정정이다. 검수자가 평가 항차에서 reserve 의 값을 이미 재 보았다.
"""exp-050: rand 2×4 칸의 비교 규칙을 다른 칸처럼 개발 항차 32개에서 고르고, exp-046 과 같은 평가 항차에서 다시 잰다. 학습은 없다.

exp-046 은 이 칸의 비교 규칙을 개발에서 고르지 않고 4×4 의 값(soft)을 옮겨 썼다. 내다보기 쪽 값은 exp-046 의 raw.json 을 그대로 쓴다.
usage: p43_rule2x4.py | selftest
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p39_scale as E  # noqa: E402

CELL, DEV, Q = "rand2x4", 32, 5 / 8 / 2          # Q: exp-046 과 같은 99.375% 구간의 한쪽 꼬리(%)


def play(rule, names, first, n):
    """목록 × 항차 × (미적재, overstow, |무게중심|). exp-046 의 규칙 팔과 같은 함수로 잰다."""
    return np.array([[E.job((CELL, x, i, rule, rule, {}, first, n))["out"][:3] for i in range(n)] for x in names], float)


def main():
    mc = E.shape(*E.CELLS[CELL][1:])
    dev = {r: float(E.cost(play(r, ("dev",), E.X.FIRST["dev"], DEV), mc).mean()) for r in E.X.RULES}; best = min(dev, key=dev.get)
    raw = {(j["arm"], j["name"], j["i"]): j["out"][:3] for j in json.loads((Path(__file__).resolve().parents[1] / "result/exp-046-scale/raw.json").read_text()) if j["cell"] == CELL}
    old = lambda a: np.array([[raw[a, x, i] for i in range(E.N)] for x in E.NAMES], float)
    assert (play("soft", E.NAMES, E.FIRST, E.N) == old("soft")).all(), "exp-046 과 항차가 다르다"
    A = play(best, E.NAMES, E.FIRST, E.N); C = E.cost(A, mc); L = len(E.NAMES); rng = np.random.default_rng(0)
    draws = [(rng.integers(0, L, L)[:, None], rng.integers(0, E.N, (L, E.N))) for _ in range(E.X.BOOT)]
    m = {"rand2x4_rule_index": E.X.RULES.index(best), "rand2x4_rule_C": float(C.mean())} | {f"rand2x4_dev_{r}_C": v for r, v in dev.items()}
    m |= {f"rand2x4_rule_{k}": float(v) for k, v in zip(("unplaced", "overstow", "lcg"), A.mean((0, 1)))}
    for k, arm in (("solve", "solution"), ("plain", "ungated")):
        D = C - E.cost(old(arm), mc); by = D.mean(1); t = f"rand2x4_{k}"
        m |= {t: float(D.mean()), f"{t}_ci": np.percentile([D[l, v].mean() for l, v in draws], (Q, 100 - Q)).tolist(), f"{t}_lists_better": int((by > 0).sum())} | {f"{t}_{x}": float(y) for x, y in zip(E.NAMES, by)}
    m["sota_axes_na"] = "exp-046 한 칸의 비교 규칙 정정. 외부 방법은 podbin 만"
    (Path(os.environ["PWW_RESULT_DIR"]) / "metrics.json").write_text(json.dumps(m, indent=1))


def selftest():
    """학습 목록·개발 시드만: 같은 항차를 두 번 재면 같고, 규칙마다 값이 다르다."""
    a, b = (play(r, ("dev",), E.X.FIRST["dev"], 4) for r in ("soft", "podbin"))
    assert a.shape == (1, 4, 3) and (a == play("soft", ("dev",), E.X.FIRST["dev"], 4)).all() and (a != b).any(); print("selftest ok")


if __name__ == "__main__":
    selftest() if sys.argv[1:] == ["selftest"] else main()

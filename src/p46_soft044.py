# PWW-DISCLOSURE: exp-044 의 결과와 모의 심사(REV-03, 20261227-190022-re-review)를 본 뒤 만든 사후 추가다. 확인이 아니며 판정에 쓰지 않는다.
"""exp-053: exp-044 의 평가 항차에서 내다보기의 바탕 규칙 soft 를 혼자 쓴 비용을 잰다. rand184 는 exp-044 가 이미 쟀다. 학습도 내다보기도 새로 돌리지 않는다.

내다보기 쪽 값은 exp-044 의 raw.json 을 그대로 쓴다.
usage: p46_soft044.py | selftest
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p37_confirm as E  # noqa: E402
from p45_tint import tci  # noqa: E402

CELLS, Q = ("rand144", "desc184", "late184"), .5          # Q: exp-044 와 같은 99% 구간의 한쪽 꼬리(%)


def play(cond, rule, names, first, n):
    """목록 × 항차 × (미적재, overstow, |무게중심|). exp-044 의 규칙 팔과 같은 함수로 잰다."""
    return np.array([[E.look(cond, x, i, rule, 0, 0, first, n)[:3] for i in range(n)] for x in names], float)


def main():
    raw = {(j["cond"], j["arm"], j["name"], j["i"]): j["out"][:3] for j in json.loads((Path(__file__).resolve().parents[1] / "result/exp-044-confirm/raw.json").read_text()) if j["arm"] != "gate_policy"}
    L = len(E.NEW); rng = np.random.default_rng(0); m = {}
    draws = [(rng.integers(0, L, L)[:, None], rng.integers(0, E.N, (L, E.N))) for _ in range(E.X.BOOT)]
    for c in CELLS:
        old = lambda a: np.array([[raw[c, a, x, i] for i in range(E.N)] for x in E.NEW], float)
        assert (play(c, E.BASE[c][0], E.NEW, E.FIRST, E.N) == old("rule")).all(), "exp-044 와 항차가 다르다"
        cost = lambda a: a @ (E.X.P.W_UNPL, 1., E.S.W * E.CONDS[c][1])
        A = play(c, "soft", E.NEW, E.FIRST, E.N); C = cost(A)
        m |= {f"{c}_soft_{k}": float(v) for k, v in zip(("unplaced", "overstow", "lcg", "C"), (*A.mean((0, 1)), C.mean()))}
        for k, arm in (("soft_minus_solution", "solution"), ("soft_minus_ungated", "ungated"), ("soft_minus_rule", "rule")):
            D = C - cost(old(arm)); by = D.mean(1); t = f"{c}_{k}"
            m |= {t: float(D.mean()), f"{t}_ci": np.percentile([D[l, v].mean() for l, v in draws], (Q, 100 - Q)).tolist(), f"{t}_t95": tci(by, .95), f"{t}_t99": tci(by, .99), f"{t}_lists_better": int((by > 0).sum())} | {f"{t}_{x}": float(y) for x, y in zip(E.NEW, by)}
    m["sota_axes_na"] = "exp-044 표의 빈칸인 바탕 규칙 단독 비용. 외부 방법은 podbin 만"
    (Path(os.environ["PWW_RESULT_DIR"]) / "metrics.json").write_text(json.dumps(m, indent=1))


def selftest():
    """학습 목록·개발 시드만: 같은 항차를 두 번 재면 같고, 규칙이 다르면 값이 다르다."""
    for c in CELLS:
        a, b = (play(c, r, ("dev",), E.X.FIRST["dev"], 3) for r in ("soft", "keep"))
        assert a.shape == (1, 3, 3) and (a == play(c, "soft", ("dev",), E.X.FIRST["dev"], 3)).all() and (a != b).any()
    print("selftest ok")


if __name__ == "__main__":
    selftest() if sys.argv[1:] == ["selftest"] else main()

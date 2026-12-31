# PWW-DISCLOSURE: exp-055·056 의 결과와 원고 평가 패널(20261230-173312)의 지적을 본 뒤 만들었다. DTU 는 개발용 문제(번호 1)만 읽고, 평가에 쓴 번호 2 는 읽지 않는다.
"""exp-057: 식 (1)의 비용을 한 수만 앞서 최소화하는 규칙 둘(exp-051 과 같은 것)이 DTU 개발용 27문제에서 기존 규칙 7개보다 싼가. 내다보기와 학습은 없다.

왜: 둘째 벤치마크의 절감은 거의 전부 균형 항인데, 기존 규칙은 균형을 마지막 기준으로만 쓴다. exp-051 은 첫 벤치마크의 개발 항차만 봤다.
usage: p50_costrule_dtu.py | selftest
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p44_costrule as R  # noqa: E402
import p48_confirm as V  # noqa: E402

X, FIRST, N = V.X, 930000, 12       # 개발 시드
ARMS = (*X.RULES, *R.NEW)


def job(a):
    """문제 하나의 항차 n 개를 팔마다 싣는다. 항차마다 (미적재, overstow, |무게중심|)."""
    root, cond, name, n = a; order, mc = V.C.CONDS[cond]
    assert name.endswith("_1"), "평가에 쓴 문제는 읽지 않는다"
    v, pos, reef, _ = V.voyages(root, name, order, mc, n, FIRST)
    return dict(cond=cond, name=name, out={r: X.sail(v, pos, reef, lambda f: R.pick(f, r)).tolist() for r in ARMS})


def summary(raw):
    m = {}
    for c in V.CONDS:
        T = {j["name"]: j["out"] for j in raw if j["cond"] == c}
        A = {r: np.array([[T[f"{v}_{p}_0_{u}_1"][r] for u in V.FILL] for v, p in V.GROUPS]) for r in ARMS}      # 묶음 × 적재율 × 항차 × 3
        C = {r: a @ (X.P.W_UNPL, 1., V.S.W * V.C.CONDS[c][1]) for r, a in A.items()}
        old, new = (min(K, key=lambda r: C[r].mean()) for K in (X.RULES, R.NEW)); D = C[new] - C[old]
        for r in ARMS:
            m |= {f"{c}_{r}_{q}": float(x) for q, x in zip(("unplaced", "overstow", "lcg", "C"), (*A[r].mean((0, 1, 2)), C[r].mean()))}
        m |= {f"{c}_best_index": X.RULES.index(old), f"{c}_new_index": R.NEW.index(new), f"{c}_new_minus_best": float(D.mean()),
              f"{c}_groups_new_worse": int((D.mean((1, 2)) > 0).sum()), f"{c}_choice_changes": int(D.mean() < 0)}
    return m | dict(n_choice_changes=sum(m[f"{c}_choice_changes"] for c in V.CONDS), min_new_minus_best=min(m[f"{c}_new_minus_best"] for c in V.CONDS),
                    n_voyages_used=sum(len(j["out"][ARMS[0]]) for j in raw), sota_axes_na="개발용 문제에서 비교 규칙의 후보를 늘린 점검. 새 방법의 비교가 아니다")


def main():
    from pww_data import resolve
    root, rd = str(resolve("stowage-masterplanning")), Path(os.environ["PWW_RESULT_DIR"])
    raw = V.C.pool([(root, c, f"{v}_{p}_0_{u}_1", N) for c in V.CONDS for v, p in V.GROUPS for u in V.FILL], job)
    (rd / "raw.json").write_text(json.dumps(raw)); (rd / "metrics.json").write_text(json.dumps(summary(raw), indent=1)); print("done")


def selftest():
    """규칙 팔은 확인 실험의 job 과 같은 값을 낸다. 판정식은 값을 아는 가짜 결과로 본다."""
    from pww_data import resolve
    root = str(resolve("stowage-masterplanning"))
    for c in V.CONDS:
        r = job((root, c, "S_5_0_60_1", 2))
        assert all(np.allclose(r["out"][k][1], V.job((root, c, "S_5_0_60_1", 1, k, FIRST, 2, 4))["out"][:3]) for k in ("soft", "keep", "podbin"))
    fake = lambda cost: [dict(cond=c, name=f"{v}_{p}_0_{u}_1", out={k: [[0, 5 if k == "keep" else cost if k == "cost" else 9, 0.]] * 2 for k in ARMS}) for c in V.CONDS for v, p in V.GROUPS for u in V.FILL]
    a, b = summary(fake(7)), summary(fake(3))
    assert a["n_choice_changes"] == 0 and a["min_new_minus_best"] == 2 and a["rand184_groups_new_worse"] == 9 and X.RULES[a["rand184_best_index"]] == "keep" and a["n_voyages_used"] == 108
    assert b["n_choice_changes"] == 2 and b["min_new_minus_best"] == -2; print("selftest ok")


if __name__ == "__main__":
    selftest() if sys.argv[1:] == ["selftest"] else main()

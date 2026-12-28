# PWW-DISCLOSURE: 모의 심사(paper/reviews/ai-simulated/20261227-180415-core)를 받고, 개발 항차에서 진단한 뒤 만들었다. 평가 항차는 쓰지 않는다.
"""exp-051: 식 (1)의 비용을 한 수만 앞서 최소화하는 규칙을 후보에 넣으면, 개발 항차가 고르는 비교 규칙이 바뀌는가. 학습은 없다.

왜: 심사 좌석 셋이 "규칙은 비용식을 모르고 rollout 은 안다"고 했다. 비교 규칙은 개발 항차 32개에서 골랐으므로, 새 규칙이 거기서 더 싸지 않으면 원고의 비교 상대는 그대로다.
usage: p44_costrule.py | selftest
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p39_scale as E  # noqa: E402

X, DEV = E.X, 32
# 첫 실험의 rand184·late184 는 rand8x4·late8x4 와 같은 조건이라 따로 두지 않는다
CONF = {"rand144": ("rand", 8, 4, 144), "desc184": ("desc", 8, 4, 184)} | {c: (*v, None) for c, v in E.CELLS.items()}
NEW = ("cost", "cost_reserve")      # cost_reserve: 남은 냉동 화물의 자리가 모자랄 때 일반 화물을 냉동 베이 밖으로 돌린다(reserve 와 같은 조건)


def pick(f, name):
    """놓은 뒤의 재취급 증가분 + 2N × |무게중심| 이 가장 작은 베이. 놓을 수 있는 베이가 있을 때만 부르므로 미적재는 늘지 않는다."""
    if name not in NEW:
        return f.rule(name)
    ok, _, blk, _ = f.lk; c = f.now(f.q)
    k = np.where(ok, blk + E.W * f.n * np.abs(f.mom[:, :1] + c[:, 3:] * f.pos) / (f.mom[:, 1:] + c[:, 3:]), np.inf)
    if name == "cost_reserve":
        short = (X.B.TIERS - f.h[:, f.reef_ok]).sum((1, 2)) - c[:, 1] < f.now(f.cold)
        k = k + 1e6 * (((c[:, 2] == 0) & short)[:, None] & f.reef_ok)
    return k.argmin(1)


def play(conf, n):
    """규칙마다 개발 항차 n 개의 (미적재, overstow, |무게중심|)과 화물 수."""
    order, b, s, mc = CONF[conf]; mc0 = E.shape(b, s); mc = mc or mc0
    v, pos, reef, _ = X.fixed("dev", order, mc, n)
    return {r: X.sail(v, pos, reef, lambda f: pick(f, r)) for r in (*X.RULES, *NEW)}, mc


def main():
    m = {}
    for conf in CONF:
        A, mc = play(conf, DEV); C = {r: E.cost(a, mc) for r, a in A.items()}
        old, new = (min(R, key=lambda r: C[r].mean()) for R in (X.RULES, NEW))
        m |= {f"{conf}_{r}_C": float(c.mean()) for r, c in C.items()}
        m |= {f"{conf}_{r}_{k}": float(x) for r in NEW for k, x in zip(("unplaced", "overstow", "lcg"), A[r].mean(0))}
        m |= {f"{conf}_best_index": X.RULES.index(old), f"{conf}_new_minus_best": float((C[new] - C[old]).mean()), f"{conf}_choice_changes": int(C[new].mean() < C[old].mean())}
    m["n_configurations"], m["n_choice_changes"] = len(CONF), sum(m[f"{c}_choice_changes"] for c in CONF)
    m["min_new_minus_best"] = min(m[f"{c}_new_minus_best"] for c in CONF)
    m["sota_axes_na"] = "개발 항차에서 비교 규칙의 후보를 늘린 점검. 새 방법의 비교가 아니다"
    (Path(os.environ["PWW_RESULT_DIR"]) / "metrics.json").write_text(json.dumps(m, indent=1)); print(json.dumps({k: v for k, v in m.items() if k[:2] in ("n_", "mi")}))


def selftest():
    """새 규칙이 고른 베이가, 베이마다 실제로 놓아 본 비용 가운데 가장 싼 것과 같다. 기존 규칙은 exp-046 의 모의와 같은 값을 낸다."""
    import copy
    order, b, s, _ = CONF["rand8x4"]; mc = E.shape(b, s); v, pos, reef, _ = X.fixed("dev", order, mc, 2)
    f = X.Fleet(pos, reef, 1); f.start(0, v[0]); f.see(); seen = 0
    while f.t[0] < f.n:
        def after(a):
            g = copy.deepcopy(f); g.put(np.array([a])); return g.over[0] + E.W * f.n * g.lcg()[0]
        ok = np.flatnonzero(f.lk[0][0]); a = int(pick(f, "cost")[0]); real = [after(x) for x in ok]
        assert abs(after(a) - min(real)) < 1e-9; seen += len(ok) > 1; f.put(np.array([a])); f.see()
    assert seen > 50
    A, _ = play("rand8x4", 2)
    assert np.allclose(A["soft"][0], E.job(("rand8x4", "dev", 0, "soft", "soft", {}, X.FIRST["dev"], 2))["out"][:3]); print("selftest ok")


if __name__ == "__main__":
    selftest() if sys.argv[1:] == ["selftest"] else main()

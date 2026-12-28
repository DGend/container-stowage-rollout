# PWW-DISCLOSURE: exp-040 의 결과를 본 뒤, 심사 지적 R1-6(시간)과 R2-8(학습 모형마다의 값)에 답하려고 저장된 값을 모은다. 비교 판정에 쓰지 않는다.
"""exp-049: exp-040 의 raw.json 에서 학습 시간과 모형(학습 시드)별 비용을 모은다. 새 학습은 하지 않는다.

train_s 는 한 프로세스(스레드 1개)의 누적 경과 초이고 평가 시간은 들어 있지 않다. 모방으로 시작한 팔은 0 에피소드 값이 준비와 모방 시간이다.
모형별 비용은 마지막 시점, 배우지 않은 목록(held)의 항차 평균이다.
usage: p42_traintime.py | selftest
"""
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

RD = Path(__file__).resolve().parents[1] / "result/exp-040-relearn"
W = lambda cond: (20., 1., 2. * int(cond[-3:]))         # exp-040 의 비용: 20×미적재 + overstow + 2×화물 수×|무게중심|


def collect(raw, rule_cost):
    """rule_cost: 조건 → 최선 규칙의 비용. 시드 평균·최소·최대와, 규칙보다 싼 모형의 수. 시드 수가 팔마다 다르면 멈춘다."""
    T, S, m = defaultdict(list), defaultdict(list), {}
    for j in raw:
        k = f"{j['cond']}_{j['arm']}"
        for c in j["ckpts"]:
            T[f"{k}_ep{c['episodes']}_train_s"].append(c["train_s"])
        S[j["cond"], k].append(float((np.array(j["ckpts"][-1]["runs"]["held"]) @ W(j["cond"])).mean()))
    assert len({len(v) for v in (*T.values(), *S.values())}) == 1, "시드 수가 다르다"
    for k, v in [*T.items(), *((f"{k}_model_C", v) for (_, k), v in S.items())]:
        m |= {k: sum(v) / len(v), f"{k}_min": min(v), f"{k}_max": max(v)}
    return m | {f"{k}_models_below_rule": sum(x < rule_cost[c] for x in v) for (c, k), v in S.items()}


def selftest():
    run = lambda c: dict(held=[[0, c, 0.], [0, c, 0.]])
    raw = [dict(cond="x144", arm="a", ckpts=[dict(episodes=0, train_s=0., runs=run(9)), dict(episodes=9, train_s=s, runs=run(s))]) for s in (1., 3.)]
    m = collect(raw, {"x144": 2.})
    assert (m["x144_a_ep9_train_s"], m["x144_a_ep9_train_s_min"], m["x144_a_ep9_train_s_max"], m["x144_a_ep0_train_s"]) == (2, 1, 3, 0)
    assert (m["x144_a_model_C"], m["x144_a_model_C_max"], m["x144_a_models_below_rule"]) == (2, 3, 1)
    try: collect(raw + [dict(raw[0], cond="d144")], {"x144": 2., "d144": 2.})
    except AssertionError: print("selftest ok"); return
    raise SystemExit("빠진 시드를 놓쳤다")


def main():
    from p33_relearn import RULES
    d, old = json.loads((RD / "raw.json").read_text()), json.loads((RD / "metrics.json").read_text())
    conds = sorted({j["cond"] for j in d["raw"]})
    m = collect(d["raw"], {c: old[f"{c}_held_{RULES[old[f'{c}_best_rule']]}_C"] for c in conds})
    for k in [k for k in m if k.endswith("_model_C")]:          # 모형 평균은 exp-040 이 낸 값과 같아야 한다
        c, a = k.removesuffix("_model_C").split("_", 1); assert abs(m[k] - old[f"{c}_held_{a}_ep24000_C"]) < 1e-9, k
    (Path(os.environ["PWW_RESULT_DIR"]) / "metrics.json").write_text(json.dumps(m | {"sota_axes_na": "exp-040 의 시간·모형별 집계. 새 비교가 아니다"}, indent=1))


if __name__ == "__main__":
    selftest() if "selftest" in sys.argv else main()

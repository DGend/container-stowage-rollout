# PWW-DISCLOSURE: exp-042 결과를 본 뒤 그 결론을 반증하려고 설계했다. 평가 항차와 gate_policy 값은 exp-042 의 것을 다시 쓴다. 등록: paper/targets/prereg-exp-043.md
"""exp-043: 규칙 7종 모두에 exp-042 와 같은 문턱 내다보기를 얹고, 개발 시드에서 가장 싼 바탕을 골라 rand144 에서 gate_policy 와 견준다.

usage: p36_bestbase.py [--smoke] | selftest
"""
import json
import os
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p35_samelook as S  # noqa: E402

X, COND, MC, DEV_N = S.X, "rand144", 144, 64
PREV = Path(__file__).resolve().parents[1] / "result/exp-042-samelook/raw.json"
cost = lambda a: np.asarray(a, float)[..., :3] @ (X.P.W_UNPL, 1., S.W * MC)


def job(a):
    name, i, rule, first, n = a
    v, pos, reef, _ = X.fixed(name, "rand", MC, n, first); r = lambda f: f.rule(rule)
    g = np.random.default_rng([X.O.SEED, first, i, 42])          # exp-042 와 같은 난수
    return dict(name=name, i=i, rule=rule, out=S.sail(v[i], pos, reef, lambda f: S.gate(f, r, "rand", g)))


def summary(raw, prev, n):
    """prev: exp-042 의 gate_policy, 목록 × 항차 × 학습 시드 × 4."""
    T = {(j["name"], j["i"], j["rule"]): j["out"] for j in raw}; m, rng = {}, np.random.default_rng(0)
    nd = 1 + max(i for x, i, _ in T if x == "dev")
    dev = {r: float(cost([T["dev", i, r] for i in range(nd)]).mean()) for r in X.RULES}
    best = min(dev, key=dev.get); P = cost(prev); m["best_rule_index"] = X.RULES.index(best)
    L, _, K = P.shape
    draws = [(rng.integers(0, L, L), rng.integers(0, n, (L, n)), rng.integers(0, K, K)) for _ in range(X.BOOT)]
    for r in X.RULES:
        A = np.array([[T[x, i, r] for i in range(n)] for x in S.NEW], float); C = cost(A); D = C[..., None] - P; by = D.mean((1, 2))
        q = np.percentile([D[l[:, None, None], v[..., None], s].mean() for l, v, s in draws], S.CI)
        m |= {f"{r}_dev_C": dev[r], f"{r}_C": float(C.mean()), f"{r}_minus_policy": float(D.mean()), f"{r}_minus_policy_ci": q.tolist(), f"{r}_lists_better": int((by > 0).sum())}
        m |= {f"{r}_{k}": float(x) for k, x in zip(("unplaced", "overstow", "lcg", "decision_s"), A.mean((0, 1)))} | {f"{r}_minus_policy_{x}": float(y) for x, y in zip(S.NEW, by)}
        if r == best:
            m["learn_best"], m["learn_best_ci"] = float(D.mean()), q.tolist()
            m["learn_best_W"] = int(q[0] > 0 and D.mean() >= max(1, .1 * C.mean()) and (by > 0).all())
    return m


def selftest():
    prev = np.zeros((4, 3, 2, 4)); prev[..., 1] = 5
    mk = lambda new: [dict(name=x, i=i, rule=r, out=[0, (3 if r == "soft" else 9) if x == "dev" else new, 0., 0.]) for x in ("dev",) + S.NEW for i in range(3) for r in X.RULES]
    a, b = summary(mk(10), prev, 3), summary(mk(2), prev, 3)
    assert X.RULES[a["best_rule_index"]] == "soft" and a["learn_best"] == 5 and a["learn_best_W"] == 1 and b["learn_best"] == -3 and b["learn_best_W"] == 0
    # 바탕이 keep 이면 exp-042 의 gate_rule 을 그대로 다시 낸다
    old = {(j["name"], j["i"]): j["out"]["gate_rule"][0] for j in json.loads(PREV.read_text()) if j["cond"] == COND}
    for x in ("VSLow1", "VSLow3"):      # 학습한 목록으로만 대조한다. 새 목록의 규칙별 값은 열지 않는다
        assert job((x, 0, "keep", S.FIRST, 1))["out"][:3] == old[x, 0][:3]
    print("selftest ok")


def main(smoke):
    rd = Path(os.environ["PWW_RESULT_DIR"]); nd, n = (2, 0) if smoke else (DEV_N, S.N)
    jobs = [("dev", i, r, X.FIRST["dev"], nd) for i in range(nd) for r in X.RULES] + [(x, i, r, S.FIRST, n) for i in range(n) for x in S.NEW for r in X.RULES]
    with get_context("fork").Pool(int(os.environ.get("P36_PROCS", 32))) as p:
        raw = []
        for k, r in enumerate(p.imap_unordered(job, jobs, chunksize=1), 1):
            raw.append(r); print(f"PWW_PROGRESS {k}/{len(jobs)}", flush=True)
    (rd / "raw.json").write_text(json.dumps(raw))
    if smoke:
        return
    V = {(j["name"], j["i"]): j["out"]["gate_policy"] for j in json.loads(PREV.read_text()) if j["cond"] == COND}
    m = summary(raw, np.array([[V[x, i] for i in range(n)] for x in S.NEW], float), n)
    (rd / "metrics.json").write_text(json.dumps(dict(m, sota_axes_na="학습의 몫이 바탕 규칙의 선택에 달렸는지의 반증 시험. 외부 방법과의 비교가 아니다"), indent=1))


if __name__ == "__main__":
    selftest() if "selftest" in sys.argv else main("--smoke" in sys.argv)

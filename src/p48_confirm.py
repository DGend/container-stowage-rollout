# PWW-DISCLOSURE: exp-039p~053 과 개발 항차 비교(exp-054d)를 본 뒤 썼다. 확인 자료의 비용은 보지 않았다. 등록: paper/targets/prereg-exp-055.md
"""exp-055: 현재 방법(soft 바탕, 표본 64, 문턱 2배)을 비용을 본 적 없는 DTU 마스터플래닝 문제(번호 2, 기존 화물 0%)의 첫 항구 선적분에서 한 번 확인한다.

usage: p48_confirm.py [--smoke] | selftest
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p37_confirm as C  # noqa: E402

S, X, M, Z = C.S, C.X, C.M, C.Z
ROOT, FIRST, N, CONDS = Path(__file__).resolve().parents[1], 1300000, 12, ("rand184", "late184")
GROUPS = [(v, p) for v in "SML" for p in (5, 7, 10)]; FILL = (60, 70, 80)      # 독립으로 세는 묶음은 선박 × 항구 수
ARMS = ("gate", "ungated", *X.RULES)
TESTS = {("rand184", "solve"): "best_rule", ("rand184", "noise"): "ungated", ("late184", "solve"): "best_rule"}
CI = (100 * .05 / 3 / 2, 100 - 100 * .05 / 3 / 2)       # 판정 3개 보정
COUNT = [0]


class Counted(S.Sim):
    """실제로 돌린 모의 횟수를 센다."""

    def __init__(self, f, F, copies):
        super().__init__(f, F, copies); COUNT[0] += len(F) * copies


S.Sim = Counted


def cargo(root, name):
    """첫 항구에서 싣는 화물을 구간별 개수대로 펼친다: (양하항, TEU, 냉동, 무게[톤])."""
    L = [l.split() for l in (Path(root) / "Instances" / f"{name}.txt").read_text().splitlines() if l.strip()]
    P, T = int(L[0][0]), int(L[0][4]); k = next(i for i, l in enumerate(L) if len(l) == 3 and l[2] in ("DC", "HC", "RC", "HR"))
    ty, out = L[k:k + T], []
    for l in L[k + T:k + T + P * (P - 1) // 2]:
        if l[0] == "1":
            for (size, w, kind), c in zip(ty, l[2:]):
                out += [(int(l[1]) - 1, int(size) // 20, int(kind in ("RC", "HR")), float(w))] * int(c)
    return np.array(out, float), P


def voyages(root, name, order, mc, n, first):
    """용량 안의 부분표본 n 개(시드 순서대로)와 버린 개수."""
    q, P = cargo(root, name); _, _, pos, reef = X.P.voyage(X.SETS["dev"], mc, 930000); out, s = [], first
    while len(out) < n:
        g = np.random.default_rng([X.O.SEED, s, *name.encode()]); a = q[g.choice(len(q), mc, False)]; port = np.zeros(mc, int)
        if X.fits(a, reef):
            i = X.O.shuffle(a, port, order, g); out.append((a[i], port[i], P, q[:, 3].max()))
        s += 1
    return out, pos, reef, s - first - n


def sim_seed(name, cond, i, first):
    """모의 난수의 씨. 문제·순서 조건·항차마다 다르고, 같은 항차의 팔끼리는 같다(짝 비교)."""
    return [X.O.SEED, first, i, 42, CONDS.index(cond), *name.encode()]


def pick_mean(D, draw):
    """묶음 → 문제 → 항차 중첩 재표집 한 번의 평균. 같은 묶음이 두 번 뽑혀도 자리마다 문제와 항차를 따로 뽑는다."""
    g, f, v = draw
    return D[g[:, None, None], f[..., None], v].mean()


def job(a):
    root, cond, name, i, arm, first, n, m = a; order, mc = C.CONDS[cond]
    v, pos, reef, drop = voyages(root, name, order, mc, n, first); COUNT[0] = 0
    S.M = m; g = np.random.default_rng(sim_seed(name, cond, i, first)); soft = lambda f: f.rule("soft")
    pick = (lambda f: f.rule(arm)[0]) if arm in X.RULES else lambda f: S.gate(f, soft, order, g, z=Z if arm == "gate" else 0.)
    out = S.sail(v[i], pos, reef, pick)
    return dict(cond=cond, name=name, i=i, arm=arm, out=out, sims=COUNT[0], drop=drop, over=int(not X.fits(v[i][0], reef)))


def summary(raw, n):
    method, m, rng, G = "gate", {}, np.random.default_rng(0), len(GROUPS)
    draws = [(rng.integers(0, G, G), rng.integers(0, len(FILL), (G, len(FILL))), rng.integers(0, n, (G, len(FILL), n))) for _ in range(X.BOOT)]
    for c in dict.fromkeys(j["cond"] for j in raw):
        T, mc = {}, C.CONDS[c][1]
        for j in raw:
            if j["cond"] == c:
                T.setdefault(j["arm"], {})[j["name"], j["i"]] = j["out"] + [j["sims"]]
        A = {k: np.array([[[t[f"{v}_{p}_0_{u}_2", i] for i in range(n)] for u in FILL] for v, p in GROUPS], float) for k, t in T.items()}     # 묶음 × 적재율 × 항차 × 5
        cost = {k: a[..., :3] @ (X.P.W_UNPL, 1., S.W * mc) for k, a in A.items()}
        best = min(X.RULES, key=lambda r: cost[r].mean()); A["best_rule"], cost["best_rule"] = A[best], cost[best]; m[f"{c}_best_rule_index"] = X.RULES.index(best)
        for k, a in A.items():
            m |= {f"{c}_{k}_{q}": float(x) for q, x in zip(("unplaced", "overstow", "lcg", "decision_s", "sims", "C"), (*a.mean((0, 1, 2)), cost[k].mean()))}
            m |= {f"{c}_{k}_C_{v}{p}": float(x) for (v, p), x in zip(GROUPS, cost[k].mean((1, 2)))}      # 어느 묶음에서 지는지 보이는 지도
        for (cc, key), other in TESTS.items():
            if cc != c:
                continue
            D = cost[other] - cost[method]; by = D.mean((1, 2)); u, w = A[other], A[method]
            ci = lambda D: np.percentile([pick_mean(D, d) for d in draws], CI)
            E = (u - w)[..., :2] @ (X.P.W_UNPL, 1.); q, qe = ci(D), ci(E)       # E: 무게중심 항을 뺀 비용의 차이
            m |= {f"{c}_{key}": float(D.mean()), f"{c}_{key}_ci": q.tolist(), f"{c}_{key}_groups_better": int((by > 0).sum()), f"{c}_{key}_core": float(E.mean()), f"{c}_{key}_core_ci": qe.tolist()}
            harm = any(w[..., j].mean() > u[..., j].mean() for j in (0, 1)); m[f"{c}_{key}_harm"] = int(harm)
            m[f"{c}_{key}_W"] = int(q[0] > 0 and D.mean() >= max(1, .1 * cost[other].mean()) and (by > 0).sum() >= 7 and not harm and qe[0] > 0)
    m["best_rule_gap"] = rule_gap(raw, m); m["over_capacity_used"] = sum(j["over"] for j in raw)
    m["sim_total_ratio"] = m[f"rand184_{method}_sims"] / m["rand184_ungated_sims"]; m["decision_time_ratio"] = m[f"rand184_{method}_decision_s"] / m["rand184_ungated_decision_s"]
    return m


def cells(m):
    """모든 팔의 묶음별 비용이 실제로 유한한 값으로 적힌 칸 수(묶음 × 순서)."""
    return sum(all(np.isfinite(m.get(f"{c}_{k}_C_{v}{p}", np.nan)) for k in ARMS) for c in CONDS for v, p in GROUPS)


def rule_gap(raw, m):
    """원자료에서 따로 계산한 규칙별 평균 비용으로, 비교에 쓴 규칙이 정말 가장 싼지 다시 본다."""
    gap = 0.
    for c in dict.fromkeys(j["cond"] for j in raw):
        mean = {k: np.mean([X.P.W_UNPL * j["out"][0] + j["out"][1] + S.W * C.CONDS[c][1] * j["out"][2] for j in raw if j["cond"] == c and j["arm"] == k]) for k in X.RULES}
        gap = max(gap, m[f"{c}_best_rule_C"] - min(mean.values()))
    return round(float(gap), 9)


def main(smoke):
    from pww_data import resolve
    root, rd = str(resolve("stowage-masterplanning")), Path(os.environ["PWW_RESULT_DIR"])
    if smoke:       # 배선 점검: 개발 몫(번호 1)과 개발 시드만
        raw = C.pool([(root, c, "S_5_0_60_1", 0, a, 930000, 1, 4) for c in CONDS for a in ARMS], job)
        (rd / "metrics.json").write_text(json.dumps(dict(n_runs=len(raw), over_capacity_used=sum(j["over"] for j in raw)))); return
    names = [f"{v}_{p}_0_{u}_2" for v, p in GROUPS for u in FILL]
    J = [(root, c, x, i, k, FIRST, N, M) for i in range(N) for c in CONDS for x in names for k in ARMS]
    raw = C.pool(J, job); (rd / "raw.json").write_text(json.dumps(raw)); m = summary(raw, N)
    used = set(range(200, 864)) | set(range(900000, 1200000)) | set(range(2000, 4000))       # 앞선 학습·조정·평가 시드
    last = FIRST + N + max(j["drop"] for j in raw)
    m |= dict(confirm_overlap=len(used & set(range(FIRST, last))) + sum(x.endswith("_1") or x[0] == "V" for x in names),
              n_voyages_used=len({(j["cond"], j["name"], j["i"]) for j in raw}), failure_map_cells=cells(m), dropped=sum({(j["cond"], j["name"]): j["drop"] for j in raw}.values()),
              sota_axes_na="규칙과 내다보기 사이의 비교")
    (rd / "metrics.json").write_text(json.dumps(m, indent=1)); print("done")


def selftest():
    from pww_data import resolve
    root = str(resolve("stowage-masterplanning")); q, P = cargo(root, "M_7_0_70_1")
    assert P == 7 and set(q[:, 0]) == set(range(1, 7)) and set(q[:, 1]) <= {1, 2} and 1 <= q[:, 3].min() and q[:, 3].max() <= 40
    v, _, reef, _ = voyages(root, "M_7_0_70_1", "late", 184, 2, 930000); w = voyages(root, "M_7_0_70_1", "late", 184, 2, 930000)[0]
    assert all((a[0] == b[0]).all() for a, b in zip(v, w)) and not (v[0][0] == v[1][0]).all() and all(X.fits(a[0], reef) for a in v)
    r = job((root, "rand184", "S_5_0_60_1", 0, "gate", 930000, 1, 4)); assert r["sims"] > 0 and r["over"] == 0 and job((root, "rand184", "S_5_0_60_1", 0, "tight", 930000, 1, 4))["sims"] == 0
    assert len({tuple(sim_seed(f"{v}_{p}_0_{u}_2", c, i, FIRST)) for v, p in GROUPS for u in FILL for c in CONDS for i in range(N)}) == 648
    D = np.arange(8.).reshape(2, 2, 2); assert pick_mean(D, (np.array([0, 0]), np.array([[0], [1]]), np.array([[[0]], [[1]]]))) == (D[0, 0, 0] + D[0, 1, 1]) / 2
    rng = np.random.default_rng(0)

    def fake(val, un=0, lcg=0.):       # 값이 정해진 가짜 결과로 판정식을 본다
        return [dict(cond=c, name=f"{v}_{p}_0_{u}_2", i=i, arm=k, sims=0 if k in X.RULES else 100, drop=0, over=0,
                     out=[un if k == "gate" else 0, val.get(k, 30) + rng.normal(0, .1), lcg if k in X.RULES else 0., .1]) for c in CONDS for v, p in GROUPS for u in FILL for i in range(2) for k in ("gate", "ungated", *X.RULES)]
    X.BOOT, keep = 200, X.BOOT
    a = summary(fake({"gate": 5, "ungated": 9, "keep": 20}), 2)
    assert a["rand184_solve_W"] == a["rand184_noise_W"] == a["late184_solve_W"] == 1 and abs(a["rand184_solve"] - 15) < .1 and a["best_rule_gap"] == 0 and cells(a) == 18 and cells(a | {"late184_gate_C_S5": float("nan")}) == 17 and rule_gap(fake({"keep": 20, "tight": 5}), a) > 10 and X.RULES[a["rand184_best_rule_index"]] == "keep"
    b = summary(fake({"gate": 9, "ungated": 9, "keep": 20}), 2); assert b["rand184_noise_W"] == 0 and b["rand184_solve_W"] == 1       # 차이가 없으면 0
    c = summary(fake({"gate": 5, "ungated": 40, "keep": 40}, un=1), 2); assert c["rand184_solve"] > 1 and c["rand184_solve_W"] == 0       # 미적재가 늘면 0
    d = summary(fake({"gate": 20, "ungated": 30, "keep": 20}, lcg=.1), 2); assert d["rand184_solve"] > 1 and d["rand184_solve_W"] == 0       # 무게중심만으로 이기면 0
    X.BOOT = keep; print("selftest ok")


if __name__ == "__main__":
    selftest() if "selftest" in sys.argv else main("--smoke" in sys.argv)

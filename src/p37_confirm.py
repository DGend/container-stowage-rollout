# PWW-DISCLOSURE: exp-039p~043 과 개발 시드 진단(paper/targets/dev-044.json)을 본 뒤 설계했다. 등록: paper/targets/prereg-exp-044.md
"""exp-044: 규칙 soft + 문턱 내다보기가 해결책인지, 비용을 본 적 없는 목록에서 확인한다.

순서 late: 화물마다 확률 LATE 로 늦게 온다. 제때 온 화물은 항구 안에서 나중에 내릴 것부터, 늦은 화물은 그 사이 무작위 자리에 온다.
usage: p37_confirm.py [--smoke] | selftest | dev OUT.json
"""
import json
import os
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p35_samelook as S  # noqa: E402

X, LATE = S.X, .3
CONDS = {"rand144": ("rand", 144), "rand184": ("rand", 184), "desc184": ("desc", 184), "late184": ("late", 184)}
NEW = ("VMLow2", "VMMed2", "VLLow2", "VLLow3", "VLMed2", "VLMed3")       # 축소 환경에서 비용을 본 적 없는 목록
FIRST, N, M, Z, SEEDS = 980000, 36, 64, 2., range(4)
# 조건: (혼자 쓸 때 개발 비용이 가장 작은 규칙, 내다보기의 바탕). 바탕은 네 조건의 개발 비용 합이 가장 작은 soft 하나로 고정한다
BASE = {"rand144": ("keep", "soft"), "rand184": ("soft", "soft"), "desc184": ("keep", "soft"), "late184": ("keep", "soft")}
MAIN = {"solve": ("rule", "solution", tuple(CONDS)), "threshold": ("ungated", "solution", ("rand184",))}        # 대비 이름: (앞 팔, 뒤 팔, 판정하는 조건들). 앞 − 뒤 > 0 이면 뒤가 낫다
X.SETS.update({n: (f"../Vessel_{n[1]}/{n}",) for n in NEW})
_shuffle = X.O.shuffle


def shuffle(q, port, order, rng):
    """late 만 여기서 만들고 나머지는 원래 함수에 넘긴다. 색인을 돌려준다."""
    if order != "late":
        return _shuffle(q, port, order, rng)
    n, late, key = len(q), rng.random(len(q)) < LATE, rng.random(len(q))
    for p in np.unique(port):       # 제때 온 화물은 항구 안 구간 (0, 1) 에 내림차순으로 고르게, 늦은 화물은 같은 구간의 무작위 자리
        i = np.flatnonzero((port == p) & ~late); i = i[np.lexsort((rng.random(len(i)), -q[i, 0]))]
        key[i] = (np.arange(len(i)) + .5) / max(len(i), 1)
    return np.lexsort((key, port)) if n else np.zeros(0, int)


X.O.shuffle = shuffle       # p33 fixed 와 p35 futures 가 이 함수를 쓴다


def look(cond, name, i, rule, m, z, first, n):
    """규칙 바탕 내다보기 한 항차. m = 0 이면 규칙 그대로, z = 0 이면 문턱 없음."""
    order, mc = CONDS[cond]; v, pos, reef, _ = X.fixed(name, order, mc, n, first); r = lambda f: f.rule(rule)
    if not m:
        return S.sail(v[i], pos, reef, lambda f: r(f)[0])
    S.M, g = m, np.random.default_rng([X.O.SEED, first, i, 42])
    return S.sail(v[i], pos, reef, lambda f: S.gate(f, r, order, g, z=z))


def job(a):
    return dict(zip(("cond", "name", "i", "rule", "m", "z"), a[:6])) | {"out": look(*a)}


def pool(jobs, fn=job):
    with get_context("fork").Pool(int(os.environ.get("P37_PROCS", 36))) as p:
        out = []
        for k, r in enumerate(p.imap_unordered(fn, jobs, chunksize=1), 1):
            out.append(r); print(f"PWW_PROGRESS {k}/{len(jobs)}", flush=True) if k % 50 == 0 or k == len(jobs) else None
    return out


def selftest():
    q = np.array([[d, 1, 0, 5.] for d in range(1, 14)] * 40, float); port = np.repeat([1, 2], 260); rng = np.random.default_rng(0)
    i = shuffle(q, port, "late", rng)
    assert sorted(i) == list(range(520)) and (np.diff(port[i]) >= 0).all()          # 순열이고 선적항 순
    down = np.mean(np.diff(q[i[:260], 0]) > 0); assert .1 < down < .5                 # 일부만 순서를 어긴다
    globals()["LATE"] = 0.; assert (np.diff(q[shuffle(q, port, "late", rng)[:260], 0]) <= 0).all(); globals()["LATE"] = .3
    old = json.loads((Path(__file__).resolve().parents[1] / "result/exp-042-samelook/raw.json").read_text())
    o = next(j for j in old if (j["cond"], j["name"], j["i"]) == ("rand184", "VSLow1", 0))["out"]
    assert look("rand184", "VSLow1", 0, "soft", 16, 2., S.FIRST, 1)[:3] == o["gate_rule"][0][:3]
    assert look("rand184", "VSLow1", 0, "soft", 0, 0, S.FIRST, 1)[:3] == o["rule"][0][:3]
    mk = lambda over, un=0: [0 if un == 0 else un, over, 0., 0.]
    val = {"rule": mk(20), "podbin": mk(30), "solution": mk(5), "ungated": mk(9), "gate_alone": mk(12)}
    fake = lambda v: [dict(cond="rand184", name=x, i=i, arm=k, seed=0, out=o) for x in NEW for i in range(3) for k, o in v.items()]
    keep = dict(MAIN); MAIN.clear(); MAIN["solve"] = ("rule", "solution", ("rand184",))
    a = summary(fake(val), NEW, 3); b = summary(fake(val | {"rule": mk(1, 1)}), NEW, 3)       # b: 비용은 줄지만 overstow 가 늘어난다
    assert a["rand184_solve"] == 15 and a["rand184_solve_W"] == 1 and b["rand184_solve"] == 16 and b["rand184_solve_W"] == 0 and b["rand184_solve_harm"] == 1
    MAIN.clear(); MAIN.update(keep)
    print("selftest ok")


def dev(path):
    J = [(c, "dev", i, r, m, z, X.FIRST["dev"], 32) for i in range(32) for c in CONDS for r in X.RULES
         for m, z in ((0, 0), (64, 0.), (64, 2.), (16, 0.), (16, 2.)) if m != 16 or r in ("tight", "soft")]
    raw = pool(J); Path(path).write_text(json.dumps(raw))
    for c, (_, mc) in CONDS.items():
        for r in X.RULES:
            t = [c, r]
            for m, z in ((0, 0), (16, 0.), (16, 2.), (64, 0.), (64, 2.)):
                A = np.array([j["out"] for j in raw if (j["cond"], j["rule"], j["m"], j["z"]) == (c, r, m, z)], float)
                if len(A):
                    C = A[:, :3] @ (X.P.W_UNPL, 1., S.W * mc); t.append(f"M{m}z{z:.0f} {C.mean():.2f}±{C.std(ddof=1) / len(C) ** .5:.2f}({A[:, 0].mean():.2f}/{A[:, 1].mean():.1f})")
            print(*t, flush=True)


def voyage(a):
    """본실험의 일 하나: 한 항차의 한 팔. gate_policy 는 학습 시드 하나."""
    cond, name, i, arm, seed, first, n, m = a; alone, base = BASE[cond]
    if arm == "gate_policy":
        order, mc = CONDS[cond]; v, pos, reef, _ = X.fixed(name, order, mc, n, first); p = S.policy(cond, seed)
        S.M, g = m, np.random.default_rng([X.O.SEED, first, i, 42])
        out = S.sail(v[i], pos, reef, lambda f: S.gate(f, p, order, g, z=Z))
    else:
        rule, k, z = {"rule": (alone, 0, 0), "podbin": ("podbin", 0, 0), "solution": (base, m, Z), "ungated": (base, m, 0.), "gate_alone": (alone, m, Z)}[arm]
        out = look(cond, name, i, rule, k, z, first, n)
    return dict(cond=cond, name=name, i=i, arm=arm, seed=seed, out=out)


def arms(cond):
    a = ["rule", "podbin", "solution", "ungated"] + (["gate_alone"] if len(set(BASE[cond])) == 2 else [])
    return [(x, 0) for x in a] + ([("gate_policy", s) for s in SEEDS] if cond in S.CONDS else [])


def summary(raw, names, n):
    m, rng, L, tests = {}, np.random.default_rng(0), len(names), sum(len(c) for _, _, c in MAIN.values())
    ci = (100 * .05 / tests / 2, 100 - 100 * .05 / tests / 2)
    draws = [(rng.integers(0, L, L)[:, None], rng.integers(0, n, (L, n))) for _ in range(X.BOOT)]
    for c in dict.fromkeys(j["cond"] for j in raw):
        T = {(j["arm"], j["seed"], j["name"], j["i"]): j["out"] for j in raw if j["cond"] == c}
        A = {k: np.array([[[T[k, s, x, i] for i in range(n)] for x in names] for s in sorted({q[1] for q in T if q[0] == k})], float).mean(0) for k in dict.fromkeys(q[0] for q in T)}     # 목록 × 항차 × 4, 학습 시드는 평균
        C = {k: a[..., :3] @ (X.P.W_UNPL, 1., S.W * CONDS[c][1]) for k, a in A.items()}
        for k, a in A.items():
            m |= {f"{c}_{k}_{q}": float(x) for q, x in zip(("unplaced", "overstow", "lcg", "decision_s", "C"), (*a.mean((0, 1)), C[k].mean()))}
        pairs = {k: (a, b) for k, (a, b, _) in MAIN.items()} | {"learned": ("gate_policy", "solution"), "podbin": ("podbin", "solution"), "base": ("gate_alone", "solution")}
        for k, (a, b) in pairs.items():
            if a not in A:
                continue
            D = C[a] - C[b]; q = np.percentile([D[l, v].mean() for l, v in draws], ci); by = D.mean(1); u, w = A[a], A[b]
            lex = np.where(u[..., 0] != w[..., 0], np.sign(u[..., 0] - w[..., 0]), np.sign(u[..., 1] - w[..., 1]))
            m |= {f"{c}_{k}": float(D.mean()), f"{c}_{k}_ci": q.tolist(), f"{c}_{k}_lists_better": int((by > 0).sum()), f"{c}_{k}_lex": float(lex.mean()), f"{c}_{k}_lex_ci": np.percentile([lex[l, v].mean() for l, v in draws], ci).tolist()}
            m |= {f"{c}_{k}_{x}": float(y) for x, y in zip(names, by)}
            if k in MAIN and c in MAIN[k][2]:
                harm = any(w[..., j].mean() > u[..., j].mean() for j in (0, 1))      # 미적재나 overstow 의 평균이 늘면 채택하지 않는다
                m[f"{c}_{k}_harm"] = int(harm)
                m[f"{c}_{k}_W"] = int(q[0] > 0 and D.mean() >= max(1, .1 * C[a].mean()) and (by > 0).sum() >= 5 and not harm)
    return m


def main(smoke):
    rd = Path(os.environ["PWW_RESULT_DIR"])
    names, first, n, mm = (("VSLow1", "VSLow3"), 930000, 1, 4) if smoke else (NEW, FIRST, N, M)        # 배선 점검은 학습 목록·개발 시드만
    jobs = [(c, x, i, a, s, first, n, mm) for i in range(n) for c in CONDS for x in names for a, s in arms(c)]
    raw = pool(jobs, voyage); (rd / "raw.json").write_text(json.dumps(raw))
    m = summary(raw, names, n) | {f"{c}_dropped_{x}": X.fixed(x, *CONDS[c], n, first)[3] for c in CONDS for x in names}
    (rd / "metrics.json").write_text(json.dumps(dict(m, sota_axes_na="규칙·내다보기·배운 정책 사이의 비교. 외부 방법은 podbin 만"), indent=1))


if __name__ == "__main__":
    if "selftest" in sys.argv:
        selftest()
    elif "dev" in sys.argv:
        dev(sys.argv[2])
    else:
        main("--smoke" in sys.argv)

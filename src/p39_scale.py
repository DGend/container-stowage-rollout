# PWW-DISCLOSURE: exp-044·045 와 주장 비평(2026-12-26)을 본 뒤 설계했다. 목록은 exp-044 와 같고 시드와 격자가 새것이다. 등록: paper/targets/prereg-exp-046.md
"""exp-046: 격자 크기와 항구/베이 비를 바꾸며 규칙·내다보기·문턱을 재고, 순서를 다 아는 계획의 하한을 함께 구한다. 학습은 없다.

칸 = (순서, 베이, 열). 크기 축은 열 4 에 베이 4·8·16(화물 23×베이), 모양 축은 같은 항차를 4×8, 8×4, 16×2 에 싣는다.
usage: p39_scale.py [--smoke] | selftest | dev OUT.json
"""
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p37_confirm as C  # noqa: E402

S, X = C.S, C.X
B, U, W = X.B, X.P.W_UNPL, X.WS
CELLS = {f"{o}{b}x{s}": (o, b, s) for o, b, s in (("rand", 4, 4), ("rand", 8, 4), ("rand", 16, 4), ("late", 4, 4), ("late", 8, 4), ("late", 16, 4),
                                                 ("rand", 4, 8), ("rand", 16, 2), ("rand", 2, 4))}
NAMES, FIRST, N, M, Z, SMALL = C.NEW, 1000000, 36, 64, 2., 50       # SMALL: 상한의 정수 계획까지 푸는 화물 수
# 개발 시드(paper/targets/dev-046.json)에서 정한 값. 칸: (혼자 쓸 때 가장 싼 규칙, 무작위로 막는 팔이 제안을 받아들일 확률 = 해결책의 벗어난 수/제안 수)
PICK = {"rand4x4": ("soft", .225), "rand8x4": ("soft", .201), "rand16x4": ("softbal", .201), "late4x4": ("soft", .250), "late8x4": ("keep", .214),
        "late16x4": ("keep", .212), "rand4x8": ("reserve", .191), "rand16x2": ("soft", .229), "rand2x4": ("soft", .225)}      # 2x4 는 개발에서 재지 않아 4x4 의 값


def shape(b, s):
    """격자 크기는 p24 와 p31 의 모듈 값이다. 일꾼 프로세스가 칸을 바꿔 가며 쓰므로 일마다 다시 정한다. 화물 수를 돌려준다."""
    B.BAYS, B.STACKS, X.Q.CAP = b, s, b * s * B.TIERS
    return 23 * b * s // 4


class Sim(S.Sim):
    """S.Sim 과 같은 모의에서 관측에만 쓰는 배열(rem, cold, pol, scale)을 뺀 것. 큰 격자에서 메모리를 아낀다."""

    def __init__(self, f, F, copies):
        X.Fleet.__init__(self, f.pos, f.reef_ok, len(F) * copies)
        t = f.t[0]
        for k in ("h", "top", "less", "mom", "over", "unpl"):
            setattr(self, k, np.repeat(getattr(f, k), self.R, 0))
        self.tot = f.n
        q = np.stack([np.concatenate([f.q[0, t:t + 1], a, np.zeros((1, 4))]) for a, _ in F])
        self.q = np.concatenate([q] * copies)


def voyage(v, pos, reef, order, rule, m=0, z=0., p=1., key=(), known=False, probe=False):
    """한 항차. m: 표본 수(0 이면 규칙만), z: 문턱, p: 벗어나자는 제안을 받아들일 확률, known: 실제 순서를 안다.

    돌려주는 값: 미적재, overstow, |무게중심|, 결정당 초, 결정 수, 제안 수, 벗어난 수, 약하게 벗어난 수(문턱 아래), 약한 이탈의 이득 합, 강한 이탈의 이득 합.
    이득은 고를 때 쓰지 않은 새 표본으로 다시 잰, 규칙으로 끝까지 갈 때보다 줄어든 비용이다. 순서를 정하는 분포를 정확히 알면
    규칙의 기대 비용 − 이 팔의 기대 비용 = 벗어난 결정마다의 이득의 합이다(성능 차이 보조정리). 그래서 두 합이 이득의 출처를 가른다.
    """
    f, t0, off = X.Fleet(pos, reef, 1), time.perf_counter(), 0.
    f.start(0, v); f.see(); act = lambda g: g.rule(rule)
    g, coin, fresh = (np.random.default_rng([X.O.SEED, *key, k]) for k in (42, 43, 44)); S.M = m; cnt = np.zeros(6)
    while f.t[0] < f.n:
        a, ok, t = int(act(f)[0]), f.lk[0][0], f.t[0]; cnt[0] += 1
        if m and ok.sum() > 1 and t < f.n - 1:
            F = [(f.q[0, t + 1:-1], None)] if known else S.futures(f, order, g)
            go = lambda F, c: Sim(f, F, len(c)).finish(np.repeat(c, len(F)), act, W).reshape(len(c), -1)
            base = go(F, np.array([a]))
            if base.mean() > (U * f.unpl + f.over)[0]:                # 더 줄일 비용이 있을 때만
                cand = np.array([b for b in np.flatnonzero(ok) if b != a]); gain = base - go(F, cand); mean = gain.mean(1); i = int(mean.argmax())
                se = 0. if known else gain[i].std(ddof=1) / m ** .5
                if mean[i] > 0:
                    weak = mean[i] <= Z * se; cnt[1] += 1
                    if mean[i] > z * se and (p >= 1 or coin.random() < p):
                        if probe:
                            t1 = time.perf_counter(); F = S.futures(f, order, fresh)
                            cnt[4 if weak else 5] += (go(F, np.array([a])) - go(F, cand[i:i + 1])).mean(); off += time.perf_counter() - t1
                        a = int(cand[i]); cnt[2] += 1; cnt[3] += weak
        f.put(np.array([a])); f.see()
    return [int(f.unpl[0]), int(f.over[0]), float(f.lcg()[0]), (time.perf_counter() - t0 - off) / f.n, *cnt.tolist()]


# ---- 하한: 순서를 다 아는 계획도 이보다 작을 수 없는 20×미적재 + overstow ----
def price(q, pi, dry_only, n_pod):
    """이중값 pi 에서 가장 싼 열(실은 순서대로 쌓은 화물 묶음). 상태는 (쌓인 TEU, 가장 작은 양하항, 둘째로 작은 양하항).

    열의 비용은 화물마다 min(2, 아래에 있는 더 먼저 내릴 화물 수)의 합이라 환경의 overstow 보다 크지 않다. (값, 열들)을 돌려준다.
    """
    T, E = B.TIERS, n_pod + 1; f = np.full((T + 1, E + 1, E + 1), np.inf); f[0, E, E] = 0.; snap, ids = [], []
    low = np.arange(E + 1)
    for j in np.flatnonzero((q[:, 2] == 0) | (not dry_only)):
        p, w = int(q[j, 0]), int(q[j, 1]); snap.append(f); ids.append(j); g = f.copy(); s = f[:T + 1 - w] - pi[j]
        g[w:, p, low >= p] = np.minimum(g[w:, p, low >= p], s[:, low >= p].min(2))                       # p 가 가장 작다
        g[w:, low < p, p] = np.minimum(g[w:, low < p, p], s[:, low < p][:, :, low >= p].min(2) + 1)      # 아래에 하나 있다
        k = np.ix_(np.arange(w, T + 1), low < p, low < p); g[k] = np.minimum(g[k], s[:, low < p][:, :, low < p] + 2)
        f = g
    cols, flat = [], np.argsort(f, axis=None)[:40]
    for e in flat[f.ravel()[flat] < np.inf]:
        t, a, b = np.unravel_index(e, f.shape); v, col = f[t, a, b], []
        for h, j in zip(reversed(snap), reversed(ids)):
            if h[t, a, b] == v:
                continue
            p, w = int(q[j, 0]), int(q[j, 1]); t -= w
            if a == p:                    # p 를 놓기 전의 두 최솟값은 (b, y)
                opts = [(h[t, b, y], b, y) for y in range(b, E + 1)]
            elif b == p:                  # p 를 놓기 전은 (a, y), y 는 p 이상
                opts = [(h[t, a, y] + 1, a, y) for y in range(p, E + 1)]
            else:
                opts = []
            if a < p and b < p:
                opts.append((h[t, a, b] + 2, a, b))
            o = min(opts); assert abs(o[0] - pi[j] - v) < 1e-7; a, b = o[1], o[2]; v = h[t, a, b]; col.append(j)
        cols.append(tuple(col[::-1]))
    return float(f.min()), cols


def pairs(q, col, most=99):
    """한 열의 overstow. most 는 화물마다 세는 상한이고 2 면 price 의 비용이다."""
    pod = q[list(col), 0]
    return sum(min(most, int((pod[:k] < pod[k]).sum())) for k in range(len(pod)))


def bound(q, n_dry, n_reef, limit=300., tol=.02):
    """열 생성. (하한, 상한, 하한의 올림 전 값, 끝까지 풀었나, 초). 비용 = 20×미적재 + overstow, 순서를 다 알고 열까지 고르는 계획 기준. 상한은 화물이 SMALL 개 이하일 때만.

    하한은 Lagrange 값이라 어느 때 멈춰도 유효하고, 비용이 정수라 올림한다. 상한은 만든 열만으로 푼 정수 계획의 실제 비용이다. 둘이 같으면 최적값이다.
    """
    from scipy.optimize import Bounds, LinearConstraint, linprog, milp
    from scipy.sparse import csc_matrix
    n, t0, n_pod, best, gap = len(q), time.perf_counter(), int(q[:, 0].max()), 0., np.inf
    pool, cost, kind, have = [], [], [], set(); near = np.zeros(n)

    def add(col, reef):
        if col and (col, reef) not in have:
            have.add((col, reef)); pool.append(col); cost.append(pairs(q, col, 2)); kind.append(reef)
    for j in range(n):
        add((j,), 1)

    def master():
        r = [j for c in pool for j in c] + [n + k for k in kind]; c = [i for i, x in enumerate(pool) for _ in x] + list(range(len(pool)))
        val = np.r_[-np.ones(len(r) - len(pool)), np.ones(len(pool)), -np.ones(n)]
        return csc_matrix((val, (r + list(range(n)), c + list(range(len(pool), len(pool) + n)))), (n + 2, len(pool) + n)), np.r_[-np.ones(n), n_dry, n_reef]
    while time.perf_counter() - t0 < limit:
        A, rhs = master(); lp = linprog(np.r_[cost, np.full(n, U)], A, rhs, method="highs"); pi = np.clip(-lp.ineqlin.marginals[:n], 0, U)
        new = 0
        for x in ((near + pi) / 2, pi):           # 이중값을 지난 가장 좋은 값 쪽으로 당겨 흔들림을 줄인다. 새 열이 없으면 당기지 않은 값으로
            z = [price(q, x, d, n_pod) for d in (True, False)]
            lb = x.sum() + n_dry * min(0, z[0][0]) + n_reef * min(0, z[1][0])
            if lb > best:
                best, near = lb, x
            size = len(pool); [add(c, k) for k in (0, 1) for c in z[k][1]]; new += len(pool) - size
            if new:
                break
        gap = lp.fun - best
        if gap < tol or not new:
            break
    up = None
    if n <= SMALL:
        A, rhs = master(); real = [pairs(q, c) for c in pool]
        ip = milp(np.r_[real, np.full(n, U)], constraints=LinearConstraint(A, -np.inf, rhs), integrality=1, bounds=Bounds(0, 1), options={"time_limit": limit})
        up = None if ip.x is None else int(round(ip.fun))
    return int(np.ceil(best - 1e-6)), up, float(best), bool(gap < tol), time.perf_counter() - t0


# ---- 실행 ----
def pool(jobs, fn):
    with get_context("fork").Pool(int(os.environ.get("P39_PROCS", 36))) as p:
        out = []
        for k, r in enumerate(p.imap_unordered(fn, jobs, chunksize=1), 1):
            out.append(r); print(f"PWW_PROGRESS {k}/{len(jobs)}", flush=True) if k % 50 == 0 or k == len(jobs) else None
    return out


def job(a):
    """일 하나: 칸, 목록, 항차 번호, 팔 이름, 바탕 규칙, voyage 에 넘길 값. rule 이 None 이면 하한."""
    cell, name, i, arm, rule, kw, first, n = a; order, b, s = CELLS[cell]; mc = shape(b, s)
    v, pos, reef, drop = X.fixed(name, order, mc, n, first)
    out = bound(v[i][0], int((~reef).sum()) * s, int(reef.sum()) * s) if rule is None else voyage(v[i], pos, reef, order, rule, key=(first, i), **kw)
    return dict(cell=cell, name=name, i=i, arm=arm, dropped=drop, ports=int(len(np.unique(v[i][0][:, 0]))), n=mc, out=out)


def cost(o, n):
    o = np.asarray(o, float)
    return U * o[..., 0] + o[..., 1] + W * n * o[..., 2]


# 판정하는 대비. 이름: (칸, 앞 팔, 뒤 팔). 앞 − 뒤 > 0 이면 뒤가 낫다. 나머지 칸과 대비는 보고만 한다
MAIN = {"rand16x4_solve": ("rand16x4", "rule", "solution"), "late16x4_solve": ("late16x4", "rule", "solution"),
        "rand16x4_threshold": ("rand16x4", "ungated", "solution"), "rand4x8_threshold": ("rand4x8", "ungated", "solution"), "rand8x4_which": ("rand8x4", "veto", "solution")}
MECH = ("rand8x4_displaced", "rand8x4_noise16", "rand_late16x4_threshold")      # 기제 판정 셋. 정의는 summary 끝과 등록 문서
PAIRS = {"solve": ("rule", "solution"), "threshold": ("ungated", "solution"), "which": ("veto", "solution"), "podbin": ("podbin", "solution"), "order": ("solution", "known")}


def arms(cell):
    r, p = PICK[cell]; a = {"rule": (r, {}), "soft": ("soft", {}), "podbin": ("podbin", {}), "bound": (None, {}), "known": ("soft", dict(m=1, known=True)),
                           "ungated": ("soft", dict(m=M, probe=True)), "solution": ("soft", dict(m=M, z=Z, probe=True)), "veto": ("soft", dict(m=M, p=p, probe=True))}
    if cell == "rand8x4":
        a |= {f"{k}{m}": ("soft", dict(m=m, z=z, probe=m == 16)) for k, z in (("ungated", 0.), ("solution", Z)) for m in (16, 256)}
    return a


def summary(raw, names, n):
    """칸마다 팔의 평균, 대비의 구간, 이득의 출처, 하한. 구간은 목록 → 항차로 묶어 다시 뽑고, 판정 8개로 보정한다."""
    m, rng, L, keep = {}, np.random.default_rng(0), len(names), {}; q = 5 / (len(MAIN) + len(MECH)) / 2
    draws = [(rng.integers(0, L, L)[:, None], rng.integers(0, n, (L, n))) for _ in range(X.BOOT)]
    ci = lambda D, p=q: np.percentile([D[l, v].mean() for l, v in draws], (p, 100 - p)).tolist()
    for c in dict.fromkeys(j["cell"] for j in raw):
        J = {(j["arm"], j["name"], j["i"]): j for j in raw if j["cell"] == c}; mc = next(iter(J.values()))["n"]; get = lambda k: np.array([[J[k, x, i]["out"] for i in range(n)] for x in names], object)
        A = {k: get(k).astype(float) for k in arms(c) if k != "bound"}; C_ = {k: cost(a, mc) for k, a in A.items()}; lb = get("bound"); b = CELLS[c][1]
        ports = np.array([[J["bound", x, i]["ports"] for i in range(n)] for x in names]); m |= {f"{c}_n": mc, f"{c}_ports": float(ports.mean()), f"{c}_ports_per_bay": float(ports.mean() / b)}
        for k, a in A.items():
            m |= {f"{c}_{k}_{x}": float(y) for x, y in zip(("unplaced", "overstow", "lcg", "decision_s", "decisions", "proposed", "moved", "moved_weak"), a.mean((0, 1)))} | {f"{c}_{k}_C": float(C_[k].mean()), f"{c}_{k}_C_per_container": float(C_[k].mean() / mc)}
        for k, (u, w) in PAIRS.items():
            D = C_[u] - C_[w]; by = D.mean(1); t = f"{c}_{k}"; I = ci(D); keep[t] = D
            m |= {t: float(D.mean()), f"{t}_ci": I, f"{t}_per_container": float(D.mean() / mc), f"{t}_lists_better": int((by > 0).sum())} | {f"{t}_{x}": float(y) for x, y in zip(names, by)}
            if t in MAIN:
                harm = any(A[w][..., j].mean() > A[u][..., j].mean() for j in (0, 1)); m[f"{t}_harm"] = int(harm)
                m[f"{t}_W"] = int(I[0] > 0 and D.mean() >= max(mc / 184, .1 * C_[u].mean()) and (by > 0).sum() >= 5 and not harm)
        for k in ("ungated", "solution", "veto"):       # 규칙 soft 보다 줄인 비용 = 약한 이탈의 이득 + 강한 이탈의 이득 + 어긋남
            D = C_["soft"] - C_[k]; e = D - A[k][..., 8] - A[k][..., 9]
            m |= {f"{c}_{k}_saved": float(D.mean()), f"{c}_{k}_from_weak": float(A[k][..., 8].mean()), f"{c}_{k}_from_weak_ci": ci(A[k][..., 8], 2.5), f"{c}_{k}_from_strong": float(A[k][..., 9].mean()), f"{c}_{k}_residual": float(e.mean()), f"{c}_{k}_residual_ci": ci(e, 2.5)}
        low, seen = lb[..., 0].astype(float), np.min([U * a[..., 0] + a[..., 1] for a in A.values()], 0)       # seen: 어느 팔이든 실제로 찾은 가장 싼 계획(무게중심은 뺌)
        if mc <= SMALL:
            seen = np.minimum(seen, np.array([[np.inf if y is None else y for y in r] for r in lb[..., 1]], float))
        assert (low <= seen).all(), "하한이 실제 계획보다 크다"
        m |= {f"{c}_lower": float(low.mean()), f"{c}_best_found": float(seen.mean()), f"{c}_optimum_known": float((low == seen).mean()), f"{c}_lower_solved": float(lb[..., 3].astype(float).mean()), f"{c}_lower_s": float(lb[..., 4].astype(float).mean())}
        m |= {f"{c}_{k}_above_lower": float((U * A[k][..., 0] + A[k][..., 1] - low).mean()) for k in ("rule", "solution", "podbin", "known")}
        if c == "rand8x4":        # 문턱이 있을 때 강한 이탈에서 얻는 이득이 더 큰가. 표본이 16개면 약한 이탈의 이득이 0 보다 작은가(부호를 바꿔 잰다)
            keep |= {"rand8x4_displaced": A["solution"][..., 9] - A["ungated"][..., 9], "rand8x4_noise16": -A["ungated16"][..., 8]}
    keep["rand_late16x4_threshold"] = keep["rand16x4_threshold"] - keep["late16x4_threshold"]       # 순서 조건 × 문턱. 목록만 짝이 맞고 항차는 서로 다르다
    for t in MECH:
        D = keep[t]; I = ci(D); by = D.mean(1); m |= {t: float(D.mean()), f"{t}_ci": I, f"{t}_lists_better": int((by > 0).sum()), f"{t}_W": int(I[0] > 0 and (by > 0).sum() >= 5)}
    return m


def main(smoke):
    rd = Path(os.environ["PWW_RESULT_DIR"])
    names, first, n = (("VSLow1", "VSLow3"), X.FIRST["dev"], 1) if smoke else (NAMES, FIRST, N)      # 배선 점검은 학습 목록·개발 시드만
    J = [(c, x, i, a, r, k | (dict(m=min(k["m"], 4)) if smoke and "m" in k else {}), first, n) for i in range(n) for c in CELLS for x in names for a, (r, k) in arms(c).items()]
    J.sort(key=lambda j: -CELLS[j[0]][1] * j[5].get("m", 0)); raw = pool(J, job); (rd / "raw.json").write_text(json.dumps(raw))
    m = summary(raw, names, n) | {f"{c}_dropped_{x}": next(j["dropped"] for j in raw if (j["cell"], j["name"]) == (c, x)) for c in CELLS for x in names}
    (rd / "metrics.json").write_text(json.dumps(dict(m, sota_axes_na="규칙과 내다보기 사이의 비교. 외부 방법은 podbin 만"), indent=1))


def dev(path):
    """개발 시드(VSLow1·3)만. dev-046.json 은 이득을 가르기 전 판(약한 제안만 다시 잼)의 출력이고 규칙과 p 는 거기서 정했다. 이 함수는 이득의 출처를 잰다."""
    arm = {"ungated": {}, "solution": dict(z=Z), "veto": None}; D = X.FIRST["dev"]
    J = [(c, "dev", i, "soft", "soft", {}, D, 32) for i in range(32) for c in CELLS]
    J += [(c, "dev", i, a, "soft", dict(m=64, probe=True) | (dict(p=PICK[c][1]) if k is None else k), D, 32) for i in range(32) for c in CELLS for a, k in arm.items()]
    J += [("rand8x4", "dev", i, "ungated16", "soft", dict(m=16, probe=True), D, 32) for i in range(32)]
    J.sort(key=lambda j: -CELLS[j[0]][1] * j[5].get("m", 0))        # 오래 걸리는 것부터
    raw = pool(J, job); Path(path).write_text(json.dumps(raw))
    for c in CELLS:
        R = {}; [R.setdefault(j["arm"], {}).__setitem__(j["i"], j["out"]) for j in raw if j["cell"] == c]
        n = next(j["n"] for j in raw if j["cell"] == c); A = {k: np.array([v[i] for i in sorted(v)], float) for k, v in R.items()}
        for k, a in A.items():
            if k != "soft":
                d = cost(A["soft"], n) - cost(a, n); e = d - a[:, 8] - a[:, 9]
                print(f"{c} {k}: C {cost(a, n).mean():.2f}, 규칙보다 {d.mean():.2f} = 약한 {a[:, 8].mean():.2f} + 강한 {a[:, 9].mean():.2f} (어긋남 {e.mean():.2f}±{e.std(ddof=1) / len(e) ** .5:.2f}), 벗어남 {a[:, 6].mean():.1f} 가운데 약한 {a[:, 7].mean():.1f}")


def selftest():
    rng, keep = np.random.default_rng(1), B.TIERS
    from itertools import product
    B.TIERS = 4
    for _ in range(12):                     # 작은 문제는 모든 배치를 세어 하한 ≤ 최적 ≤ 상한을 본다
        q = np.c_[rng.integers(1, 6, 7), rng.integers(1, 3, 7), rng.random(7) < .3, np.ones(7)].astype(float); best = 1e9
        for a in product(range(3), repeat=7):       # 0 은 마른 열, 1 은 냉동 열, 2 는 싣지 않음
            it = [[j for j in range(7) if a[j] == k] for k in range(3)]
            if max(q[it[0], 1].sum(), q[it[1], 1].sum()) <= 4 and not q[it[0], 2].any():
                best = min(best, pairs(q, it[0]) + pairs(q, it[1]) + U * len(it[2]))
        lb, ub, *_ = bound(q, 1, 1); assert lb <= best <= ub, (lb, best, ub)
    B.TIERS = keep
    raw = json.loads((Path(__file__).resolve().parents[1] / "result/exp-044-confirm/raw.json").read_text())
    mc = shape(8, 4); assert mc == 184
    for cond, order in (("rand184", "rand"), ("late184", "late")):       # exp-044 의 항차에서 같은 값이 나와야 한다
        v, pos, reef, _ = X.fixed("VLLow3", order, mc, 1, C.FIRST)
        for arm, kw in (("ungated", dict(m=64)), ("solution", dict(m=64, z=Z))):
            old = next(j for j in raw if (j["cond"], j["name"], j["i"], j["arm"]) == (cond, "VLLow3", 0, arm))["out"]
            assert voyage(v[0], pos, reef, order, "soft", key=(C.FIRST, 0), **kw)[:3] == old[:3], (cond, arm)
    for c, (order, b, s) in CELLS.items():
        mc = shape(b, s); v, pos, reef, _ = X.fixed("dev", order, mc, 1, X.FIRST["dev"]); go = lambda **k: voyage(v[0], pos, reef, order, "soft", key=(0, 0), **k)
        assert len(pos) == b and len(v[0][0]) == mc
        r = go(); assert go(m=2, p=0.)[:3] == r[:3] and go(m=2, probe=True)[:3] == go(m=2)[:3]       # 제안을 다 막으면 규칙, 다시 재는 표본은 선택을 바꾸지 않는다
        if order == "rand":                 # 원래 환경(한 척)과 마스크·결과가 같다
            e = X.order_env(order, mc, 0); e.reset(seed=3); T = e.ll.types; f = X.Fleet(pos, reef, 1)
            q = np.array([(k.pod, 2 if T[k.type_id].length == 40 else 1, e._is_reefer(k), T[k.type_id].weight) for k in e.queue], float)
            f.start(0, (q, np.array([k.pol for k in e.queue]), e.P, e.maxW)); f.see(); end = False
            while not end:
                assert (f.lk[0][0] == e.action_masks()).all(); a = f.rule("tight"); f.put(a); f.see(); _, _, end, _, info = e.step(int(a[0]))
            assert (info["overstow"], mc - info["placed"]) == (f.over[0], f.unpl[0])
    a, b = (X.fixed("dev", "rand", shape(*x), 1, X.FIRST["dev"])[0][0][0] for x in ((4, 8), (16, 2))); assert (a == b).all()      # 모양 축은 같은 항차다
    print("selftest ok")


if __name__ == "__main__":
    if "selftest" in sys.argv:
        selftest()
    elif "dev" in sys.argv:
        dev(sys.argv[2])
    else:
        main("--smoke" in sys.argv)

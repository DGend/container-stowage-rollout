# PWW-DISCLOSURE: exp-024q·025 에서 tight 가 모든 학습 정책을 이긴 뒤에 만든 진단이다. 학습용 항차만 쓴다. 등록: paper/targets/prereg-exp-026.md
"""exp-026: 규칙 tight 보다 얼마나 더 줄일 수 있나(학습 없는 여지 측정).

방법: 매 결정에서 가능한 베이마다 '여기 놓고 나머지는 tight 로 끝까지'를 모의해 (미적재 → overstow)가 가장 작은 베이를 고른다(rollout).
  known   남은 화물을 그대로 안다(정보가 완전할 때 얻는 값. 전체 최적은 아니므로 여지의 보수적인 값이다)
  sampled 적재 목록 전체, 지금까지 나온 화물, 남은 개수만 안다. 남은 화물은 그 정보로 뽑은 표본 M 개로 대신한다. 실제 남은 큐는 읽지 않는다
둘 다 지금 정책의 관측에는 없는 정보를 쓴다(paper/targets/targets.md 정보 가용성 명세의 exp-026 항목).
환경의 큐는 적재 목록에서 max_containers 개를 비복원 추출해 (POL, POD) 로 정렬한 것이고, 같은 (POL, POD) 안에서는 뽑힌 순서다.
큐 순서는 환경 그대로 쓴다. 종료는 건너뛰기(못 놓는 화물만 뺀다).
usage: p24_headroom.py [--smoke] | selftest
"""
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p0_reeval import STACKS, TIERS, RewardWeights, Vessel, load_lls  # noqa: E402
from p15_skip_eval import SkipEnv  # noqa: E402
from p21_sizetransfer import TRAIN_LISTS, net_ci  # noqa: E402
from p22_strongrules import N_PODS, act_tight  # noqa: E402

BAYS, LOADS = 8, (144, 168, 184, 200)      # TEU 용량 비 약 0.75, 0.88, 0.96, 1.04
SEEDS = tuple(range(600, 664))             # 학습용 항차에 처음 쓰는 시드
M, BIG = 16, 100000.0          # BIG: 미적재 하나가 어떤 overstow 차이보다 무겁다
MAX_POD = 13                   # 학습용 항차의 가장 큰 양하항(시험 항차 VSLow2 는 12)
MODES = ("tight", "known", "sampled")
LF = np.r_[0, np.cumsum(np.log(np.arange(1, 5000)))]      # 로그 계승


class Batch:
    """같은 배를 R 개 동시에 싣는 상태. 열 선택은 환경 _Bay._choose_col, 베이 선택은 규칙 tight 와 같다(selftest 가 환경과 대조)."""

    def __init__(self, pos, reef_ok, R=1):
        B = len(pos)
        self.pos, self.reef_ok = pos, reef_ok
        self.h, self.top = np.zeros((2, R, B, STACKS), np.int64)
        self.less = np.zeros((R, B, STACKS, MAX_POD + 2), np.int64)      # less[..., p] = POD 가 p 보다 작은 화물 수
        self.mom = np.zeros((R, 2)); self.over = np.zeros(R, np.int64); self.unpl = np.zeros(R, np.int64)

    def repeat(self, R):
        o = Batch.__new__(Batch)
        o.pos, o.reef_ok = self.pos, self.reef_ok
        for k in ("h", "top", "less", "mom", "over", "unpl"):
            setattr(o, k, np.repeat(getattr(self, k), R, axis=0))
        return o

    def look(self, c):
        """c: R×4 (POD, TEU, 냉동, 무게). 베이마다 (가능, 열, 차단 수, tight 의 정렬 키)."""
        r = np.arange(len(c)); pod, teu = c[:, 0].astype(int), c[:, 1].astype(int)
        fit = self.h + teu[:, None, None] <= TIERS
        key = np.where(fit, 1000 * ((self.top == 0) | (self.top >= pod[:, None, None])) + 400 * (self.h > 0) + 20 * self.h + self.top, -1)
        j = key.argmax(-1)
        pick = lambda x: np.take_along_axis(x, j[..., None], -1)[..., 0]
        ok = fit.any(-1) & (self.reef_ok | (c[:, 2:3] == 0))
        blk, top = pick(self.less[r, :, :, pod]), pick(self.top)
        lcg = np.abs(self.mom[:, :1] + c[:, 3:] * self.pos) / (self.mom[:, 1:] + c[:, 3:])
        k = 1000.0 * blk + 10 * np.where(top > 0, np.abs(top - pod[:, None]), N_PODS) + np.round(lcg, 9)
        return ok, j, blk, np.where(ok, k, np.inf)

    def step(self, c, a=None):
        """a 가 없으면 tight 로 놓는다. 놓을 곳이 없으면 미적재로 센다."""
        ok, j, blk, k = self.look(c)
        a = k.argmin(-1) if a is None else a
        r = np.flatnonzero(ok[np.arange(len(c)), a]); b = a[r]; q = j[r, b]; pod = c[r, 0].astype(int)
        self.over[r] += blk[r, b]; self.h[r, b, q] += c[r, 1].astype(int); self.top[r, b, q] = pod
        self.less[r, b, q] += np.arange(MAX_POD + 2) > pod[:, None]
        self.mom[r, 0] += c[r, 3] * self.pos[b]; self.mom[r, 1] += c[r, 3]
        self.unpl += 1; self.unpl[r] -= 1


def draw(grp, seen, left, rng):
    """본 화물 seen(목록 색인)과 남은 개수로 남은 큐 하나를 뽑는다. grp: 목록의 (POL, POD) 묶음 번호.

    지금 묶음에서 s 개를 봤고 k 개가 더 나올 확률은 (부분집합 수) × (본 s 개가 묶음 맨 앞에 올 확률 k!/(k+s)!) 에 비례한다.
    """
    g = grp[seen[-1]]; free = np.ones(len(grp), bool); free[seen] = False
    same, later = np.flatnonzero(free & (grp == g)), np.flatnonzero(free & (grp > g))
    s, u, v = (grp[seen] == g).sum(), len(same), len(later)
    k = np.arange(max(0, left - v), min(left, u) + 1)
    w = -LF[u - k] - LF[left - k] - LF[v - left + k] - LF[k + s]      # k 와 무관한 항은 뺐다
    p = np.exp(w - w.max()); k = rng.choice(k, p=p / p.sum())
    x = rng.choice(later, left - k, replace=False)
    return np.r_[rng.choice(same, k, replace=False), x[np.argsort(grp[x], kind="stable")]]


def run(pool, grp, taken, pos, reef_ok, mode, m, seed):
    """pool: 적재 목록 전체, grp: 그 (POL, POD) 묶음 번호, taken: 큐 순서대로의 목록 색인."""
    rng = np.random.default_rng(seed)
    S, n, dev = Batch(pos, reef_ok), len(taken), 0
    for t in range(n):
        c = pool[taken[t]][None]
        ok, _, _, k = S.look(c)
        a = int(k.argmin())
        if mode != "tight" and t < n - 1 and ok.sum() > 1:
            if mode == "known":
                futs = taken[None, t + 1:]
            else:       # taken 은 지금까지 나온 앞부분만 넘긴다
                futs = np.stack([draw(grp, taken[:t + 1], n - t - 1, rng) for _ in range(m)])
            cand = np.r_[a, [b for b in np.flatnonzero(ok[0]) if b != a]]       # tight 의 선택이 먼저라 동률이면 그대로 둔다
            sim = S.repeat(len(cand) * len(futs))
            sim.step(np.repeat(c, len(sim.h), 0), np.repeat(cand, len(futs)))
            F = pool[np.tile(futs, (len(cand), 1))]
            for i in range(F.shape[1]):
                sim.step(F[:, i])
            best = int(cand[(BIG * sim.unpl + sim.over).reshape(len(cand), -1).mean(1).argmin()])
            dev += best != a; a = best
        S.step(c, np.array([a]))
    return int(S.over[0]), int(S.unpl[0]), float(abs(S.mom[0, 0] / S.mom[0, 1])), dev


def make(mc, s):
    """환경, 적재 목록 배열, 묶음 번호, 큐의 목록 색인. 목록은 두 학습 항차를 시드로 번갈아 쓴다."""
    ll = load_lls((TRAIN_LISTS[s % len(TRAIN_LISTS)],))
    e = SkipEnv(Vessel(f"VS_p24_{BAYS}", BAYS, STACKS, TIERS, 0.1, []), ll, max_containers=mc,
                reward_weights=RewardWeights(stability=2.0), rotation="round_robin", seed=s)
    e.reset(seed=1000 + s)
    C, T = e.ll.containers, e.ll.types
    pool = np.array([(c.pod, 2 if T[c.type_id].length == 40 else 1, e._is_reefer(c), T[c.type_id].weight) for c in C], float)
    grp = np.unique([(c.pol, c.pod) for c in C], axis=0, return_inverse=True)[1].ravel()
    at = {id(c): i for i, c in enumerate(C)}
    return e, pool, grp, np.array([at[id(c)] for c in e.queue])


def job(a):
    mc, s = a
    e, pool, grp, taken = make(mc, s)
    reef = np.array([b in e.reefer_set for b in range(BAYS)])
    out = {}
    for n in MODES:
        out[n] = dict(zip(("overstow", "unplaced", "lcg", "deviations"), run(pool, grp, taken, e._bay_pos, reef, n, M, s)))
    return mc, s, float(pool[taken, 1].sum() / (BAYS * STACKS * TIERS)), out


def summary(raw):
    m, pts = {}, {}
    rng = np.random.default_rng(0)
    for mc in sorted({r[0] for r in raw}):
        rs = sorted((r for r in raw if r[0] == mc), key=lambda r: r[1])
        A = {n: np.array([[r[3][n][k] for k in ("unplaced", "overstow", "lcg", "deviations")] for r in rs], float) for n in MODES}
        pts[f"mc{mc}"] = dict(load=float(np.mean([r[2] for r in rs])), n=len(rs),
                              **{n: dict(zip(("unplaced", "overstow", "lcg", "deviations"), a.mean(0).tolist())) for n, a in A.items()})
        for n in ("known", "sampled"):
            d = A["tight"][:, :2] - A[n][:, :2]
            v = net_ci(np.where(d[:, 0] != 0, np.sign(d[:, 0]), np.sign(d[:, 1]))[None])
            i = rng.integers(0, len(rs), (5000, len(rs)))
            cut = 1 - A[n][:, 1][i].mean(1) / A["tight"][:, 1][i].mean(1)
            m[f"H_{n}_mc{mc}_net"], m[f"H_{n}_mc{mc}_net_ci95"] = v["net"], v["ci95"]
            m[f"H_{n}_mc{mc}_overstow_cut"] = float(1 - A[n][:, 1].mean() / A["tight"][:, 1].mean())
            m[f"H_{n}_mc{mc}_overstow_cut_ci95"] = [float(x) for x in np.percentile(cut, [2.5, 97.5])]
            m[f"H_{n}_mc{mc}_unplaced_diff"] = float(-d[:, 0].mean())
    return dict(m, points=pts)


def selftest():
    for mc in (144, 200):
        for s in (0, 1):
            e, pool, grp, taken = make(mc, s)
            assert (np.diff(grp[taken]) >= 0).all() and len(set(taken)) == mc and set(pool[:, 0]) <= set(range(1, MAX_POD + 1))
            reef = np.array([b in e.reefer_set for b in range(BAYS)])
            # 환경 + p22 의 tight 와 한 수씩 대조한다. 앞뒤 대칭인 베이의 동률은 p22 에서 부동소수 오차로 갈리므로 키가 같으면 그 수를 따른다
            S = Batch(e._bay_pos, reef)
            for x in pool[taken][:, None]:
                ok, _, blk, k = S.look(x)
                if ok.any():
                    m = e.action_masks(); c = e._cur(); b = act_tight(e, m, None)
                    assert c.pod == x[0, 0] and (ok[0] == m).all() and abs(k[0, b] - k.min()) < 1e-6
                    assert all(blk[0, i] == e.bays[i].peek_blocking(c.pod, int(x[0, 1])) for i in np.flatnonzero(m))
                    S.step(x, np.array([b])); info = e.step(b)[-1]
                else:
                    S.step(x)
            assert (S.over[0], S.unpl[0]) == (info["overstow"], info["target"] - info["placed"]) and abs(abs(S.mom[0, 0] / S.mom[0, 1]) - abs(e._lcg())) < 1e-9
            o, u, _, d = run(pool, grp, taken, e._bay_pos, reef, "tight", M, s)
            k = run(pool, grp, taken, e._bay_pos, reef, "known", M, s)
            assert d == 0 and (k[1], k[0]) <= (u, o), "남은 화물을 알 때의 rollout 은 tight 보다 나빠질 수 없다"
    e, pool, grp, taken = make(144, 0); short = taken[:40]
    assert run(pool, grp, short, e._bay_pos, reef, "sampled", 2, 0) == run(pool, grp, short, e._bay_pos, reef, "sampled", 2, 0)
    # 표본이 실제 뽑기와 같은 분포인가: 같은 앞부분 길이에서 '지금 묶음에 남은 수'의 평균과, 뽑은 표본의 정렬·겹침
    rng, g, d = np.random.default_rng(0), np.repeat(np.arange(4), (6, 9, 5, 10)), []
    for _ in range(20000):
        q = rng.choice(30, 15, replace=False); q = q[np.argsort(g[q], kind="stable")]; t = int(rng.integers(1, 14))
        f = draw(g, q[:t], 15 - t, rng)
        assert len(set(f) | set(q[:t])) == 15 and (np.diff(g[np.r_[q[:t], f]]) >= 0).all()
        d.append((g[f] == g[q[t - 1]]).sum() - (g[q[t:]] == g[q[t - 1]]).sum())
    assert abs(np.mean(d)) < 4 * np.std(d) / len(d) ** .5, np.mean(d)
    print("selftest ok")


if __name__ == "__main__":
    if "selftest" in sys.argv:
        selftest(); sys.exit()
    rd = Path(os.environ["PWW_RESULT_DIR"])
    seeds = (0, 1) if "--smoke" in sys.argv else SEEDS
    with Pool(16) as p:
        raw = p.map(job, [(mc, s) for mc in LOADS for s in seeds], chunksize=1)
    (rd / "raw.json").write_text(json.dumps(raw))
    m = dict(summary(raw), sota_axes_na="학습 없는 여지 측정. 학습용 항차")
    (rd / "metrics.json").write_text(json.dumps(m, indent=1))
    print(json.dumps({k: v for k, v in m.items() if k != "points"}))

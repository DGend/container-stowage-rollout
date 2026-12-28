# PWW-DISCLOSURE: exp-031d 와 미등록 확인에서 냉동 자리 회피 규칙이 강한 것을 보고 만든 판별 실험이다. 등록: paper/targets/prereg-exp-039p.md
"""exp-039p: 주어진 순서와 용량 안의 항차에서 내다보기가 냉동 자리를 지키는 규칙을 이기는지 잰다(학습 없음).

usage: p31_giveorder.py [--smoke] | selftest
"""
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p27_lookahead as P  # noqa: E402
import p29_order as O  # noqa: E402

B = P.P24
LOADS, ORDERS, RULES, N = (144, 168, 184), ("rand", "desc"), ("tight", "avoid", "soft", "reserve"), 64
DEV, FIRST = range(930000, 930064), 950000       # DEV: 바탕 규칙을 고르는 시드(exp-031d 에서 이미 봄)
CAP = B.BAYS * B.STACKS * B.TIERS
MIN_ABS, MIN_REL, TOP = 1.0, 0.1, 3
Q = [100 * 0.05 / 3 / 2, 100 - 100 * 0.05 / 3 / 2]      # 화물 수 3개를 보정한 98.33% 구간


class Ship(B.Batch):
    """Batch 에 규칙 이름과 남은 냉동 TEU(rem)를 더한 것. 규칙은 tight 의 정렬 키에 냉동 베이 벌점만 더한다."""

    def __init__(self, pos, reef, rule, rem):
        super().__init__(pos, reef)
        self.rule, self.rem = rule, np.array([float(rem)])

    def repeat(self, R):
        o = super().repeat(R)
        o.__class__, o.rule, o.rem = Ship, self.rule, np.repeat(self.rem, R)
        return o

    def look(self, c):
        ok, j, blk, k = super().look(c)
        if self.rule == "tight":
            return ok, j, blk, k
        dry = c[:, 2] == 0
        if self.rule == "reserve":      # 이 화물을 냉동 베이에 놓으면 남은 냉동 화물의 자리가 모자라는가
            dry &= (B.TIERS - self.h[:, self.reef_ok]).sum((1, 2)) - c[:, 1] < self.rem
        # soft 의 500 은 재취급 하나(1000)보다 작고 양하항 차이의 최댓값(10×N_PODS)보다 크다
        return ok, j, blk, k + (500. if self.rule == "soft" else 1e6) * (dry[:, None] & self.reef_ok)

    def step(self, c, a=None):
        super().step(c, a)
        self.rem = self.rem - c[:, 1] * c[:, 2]


def cost(S):
    return P.W_UNPL * S.unpl + S.over


def sail(q, port, pos, reef, order, rule, look=None, rng=None, prune=True):
    """look: None(규칙만) | counts(남은 집합만) | known(실제 순서). 돌려주는 값: overstow, 미적재, 벗어난 결정의 추정 이득, 모의한 결정 수."""
    S, n, gains, full = Ship(pos, reef, rule, (q[:, 1] * q[:, 2]).sum()), len(q), [], 0
    for t in range(n):
        c = q[t][None]; ok, _, _, k = S.look(c); a = int(k.argmin())
        if look and t < n - 1 and ok.sum() > 1:
            f = q[t + 1:]
            F = np.stack([f] if look == "known" else [f[O.shuffle(f, port[t + 1:], order, rng)] for _ in range(O.M)])

            def ahead(cand):
                sim = S.repeat(len(cand) * len(F))
                sim.step(np.repeat(c, len(sim.h), 0), np.repeat(cand, len(F)))
                for x in np.tile(F, (len(cand), 1, 1)).swapaxes(0, 1):
                    sim.step(x)
                return cost(sim).reshape(len(cand), -1).mean(1) - cost(S)[0]

            v = ahead(np.array([a]))
            if v[0] > 0 or not prune:
                full += 1
                cand = np.r_[a, [b for b in np.flatnonzero(ok[0]) if b != a]]      # 규칙의 수가 먼저라 동률이면 그대로 둔다
                v = np.r_[v, ahead(cand[1:])]; i = int(v.argmin())
                if i:
                    gains.append(float(v[0] - v[i]))
                a = int(cand[i])
        S.step(c, np.array([a]))
    return int(S.over[0]), int(S.unpl[0]), gains, full


def load(mc, s, order):
    q, port, pos, reef = P.voyage(P.TRAIN, mc, s)
    i = O.shuffle(q, port, order, np.random.default_rng([O.SEED, s]))
    return q[i], port[i], pos, reef


def fits(a):
    q, _, _, reef = P.voyage(P.TRAIN, *a)
    return q[:, 1].sum() <= CAP and (q[:, 1] * q[:, 2]).sum() <= CAP * reef.mean()


def dev_job(a):
    mc, s = a
    return [P.W_UNPL * r[1] + r[0] for r in (sail(*load(mc, s, "rand"), "rand", x) for x in RULES)]


def job(a):
    mc, s, base = a
    out = {}
    for order in ORDERS:
        x = load(mc, s, order)
        for arm, rule, look in [(r, r, None) for r in RULES] + [("look", base, "counts"), ("known", base, "known")]:
            t = time.perf_counter()
            r = sail(*x, order, rule, look, np.random.default_rng([O.SEED, s, 1]))
            out[f"{order}_{arm}"] = [*r, time.perf_counter() - t]
    return mc, s, out


def summary(raw, base):
    m, rng = dict(base=RULES.index(base)), np.random.default_rng(O.SEED)
    for mc in LOADS:
        R = [r[2] for r in raw if r[0] == mc]; n = len(R); i = rng.integers(0, n, (5000, n))
        for o in ORDERS:
            A = {k: np.array([r[f"{o}_{k}"][:2] for r in R], float) for k in (*RULES, "look", "known")}
            C = {k: a @ (1, P.W_UNPL) for k, a in A.items()}; tag = f"{o}_mc{mc}"
            for k, a in A.items():
                m[f"{tag}_{k}_overstow"], m[f"{tag}_{k}_unplaced"], m[f"{tag}_{k}_cost"] = *map(float, a.mean(0)), float(C[k].mean())
            best = min(RULES, key=lambda k: C[k].mean()); low = []
            for k in RULES:
                d = C[k] - C["look"]; ci = np.percentile(d[i].mean(1), Q); low.append(ci[0])
                m[f"{tag}_gain_{k}"], m[f"{tag}_gain_{k}_ci"] = float(d.mean()), [float(v) for v in ci]
            # 사전식 순승(미적재 먼저). 민감도로만 쓴다
            w = np.sign((A[best] - A["look"]) @ (1, 1e6)); m[f"{tag}_lexnet_best"], m[f"{tag}_lexnet_best_ci"] = float(w.mean()), [float(v) for v in np.percentile(w[i].mean(1), Q)]
            g = C[best].mean() - C["look"].mean()
            m[f"{tag}_best_rule"] = RULES.index(best)
            m[f"{tag}_L"] = int(min(low) > 0 and g >= MIN_ABS and g >= MIN_REL * C[best].mean() and A["look"][:, 1].mean() <= A[best][:, 1].mean())
            G = [sorted(r[f"{o}_look"][2])[::-1] for r in R]
            m[f"{tag}_dev_mean"] = float(np.mean([len(x) for x in G])); m[f"{tag}_dev_voyages"] = sum(map(bool, G))
            m[f"{tag}_top3_share"] = float(np.median([sum(x[:TOP]) / sum(x) for x in G if x])) if any(G) else 0.0
            m[f"{tag}_simulated_share"] = float(np.mean([r[f"{o}_look"][3] for r in R]) / mc)
            for k in (best, "look"):
                m[f"{tag}_{'look' if k == 'look' else 'best'}_ms_per_decision"] = float(1000 * np.mean([r[f"{o}_{k}"][4] for r in R]) / mc)
    L = {o: sum(m[f"{o}_mc{mc}_L"] for mc in LOADS) for o in ORDERS}
    m.update(fork_A=int(L["rand"] >= 2), C1=int(L["desc"] <= 1), C2=int(sum(m[f"rand_mc{mc}_top3_share"] >= .5 for mc in LOADS) >= 2))
    return m


def same_as_before(order):
    """규칙 tight 와 그 위의 내다보기는 exp-031d 의 코드와 같은 결과를 내고, 계산 절감은 결과를 바꾸지 않는다."""
    x = load(144, 0, order); rng = lambda: np.random.default_rng(3)
    assert sail(*x, order, "tight")[:2] == O.sail(*x, order, "tight", None)
    a, b = (sail(*x, order, "tight", "counts", rng(), prune=p) for p in (True, False))
    assert a[:3] == b[:3] and a[3] < b[3], "계산 절감이 결과를 바꾸면 안 된다"
    assert a[:2] == O.sail(*x, order, "counts", rng())


def selftest():
    with Pool(len(ORDERS)) as p:
        p.map(same_as_before, ORDERS)
    pos, reef = np.array([-1., 0., 1.]), np.array([True, False, False])
    dry, cold = np.array([[5., 2, 0, 10]]), np.array([[5., 2, 1, 10]])
    pick = lambda S, c: int(S.look(c)[3].argmin())
    mk = lambda rule, rem: Ship(pos, reef, rule, rem)
    seat = lambda S, b, p: S.step(np.array([[p, 2., 0, 1.]]), np.array([b]))
    for rule in RULES:
        assert pick(mk(rule, 0), cold) == 0 and np.isinf(mk(rule, 0).look(cold)[3][0, 1:]).all()
    # 같은 양하항 화물이 냉동 베이에 있어 tight 는 그 위를 고른다. 자리가 모자라면 reserve 는 피하고, 남으면 tight 와 같다
    room = B.STACKS * B.TIERS - 2
    for rule, rem, want in (("tight", 99, True), ("avoid", 0, False), ("soft", 0, False), ("reserve", room - 2, True), ("reserve", room - 1, False)):
        S = mk(rule, rem); seat(S, 0, 5.)
        assert (pick(S, dry) == 0) == want, (rule, rem)
    # 다른 베이가 모두 차면 피하는 규칙도 냉동 베이에 놓는다. 냉동 화물이 오면 rem 이 준다
    S = mk("avoid", 4); S.h[:, 1:] = B.TIERS; assert pick(S, dry) == 0
    S.step(cold); assert S.rem[0] == 2 and S.unpl[0] == 0
    # 다른 열이 모두 재취급을 만들면 soft 는 냉동 베이, avoid 는 다른 베이
    for rule, want in (("soft", True), ("avoid", False)):
        S = mk(rule, 0); S.h[:, 1:] = 2; S.top[:, 1:] = 3; S.less[:, 1:, :, 4:] = 1
        assert (pick(S, dry) == 0) == want, rule
    r = lambda o, u, g=(): [o, u, list(g), 1, .1]
    good = {f"{o}_{k}": r(1, 0, (5, 1, 1, 1, 2)) if k in ("look", "known") else r(4, 1) for o in ORDERS for k in (*RULES, "look", "known")}
    m = summary([(mc, s, good) for mc in LOADS for s in range(4)], "avoid")
    assert m["fork_A"] == 1 and m["C1"] == 0 and m["C2"] == 1 and m["rand_mc144_gain_tight"] == 23 and m["rand_mc144_top3_share"] == .8
    bad = dict(good, rand_avoid=r(1, 0)); m = summary([(mc, s, bad) for mc in LOADS for s in range(4)], "avoid")
    assert m["fork_A"] == 0 and m["rand_mc144_L"] == 0
    print("selftest ok")


if __name__ == "__main__":
    if "selftest" in sys.argv:
        selftest(); sys.exit()
    rd, smoke = Path(os.environ["PWW_RESULT_DIR"]), "--smoke" in sys.argv
    n, first = (2, 930000) if smoke else (N, FIRST)          # 배선 점검은 평가 시드를 쓰지 않는다
    with Pool(P.PROCS) as p:
        keys = [(mc, s) for mc in LOADS for s in (DEV[:4] if smoke else DEV)]
        dev = np.array(p.map(dev_job, keys)).reshape(len(LOADS), -1, len(RULES)).mean(1)
        base = RULES[int(dev.sum(0).argmin())]
        seeds, dropped = {}, {}
        for mc in LOADS:
            ok = p.map(fits, [(mc, s) for s in range(first, first + 6 * n)])
            seeds[mc] = [first + i for i, v in enumerate(ok) if v][:n]
            assert len(seeds[mc]) == n, (mc, len(seeds[mc]))
            dropped[mc] = seeds[mc][-1] - first + 1 - n
        raw = p.map(job, [(mc, s, base) for mc in LOADS[::-1] for s in seeds[mc]], chunksize=1)
    (rd / "raw.json").write_text(json.dumps(raw))
    m = summary(raw, base)
    m.update({f"dev_mc{mc}_{r}_cost": float(dev[i, j]) for i, mc in enumerate(LOADS) for j, r in enumerate(RULES)},
             **{f"dropped_mc{mc}": v for mc, v in dropped.items()}, sota_axes_na="학습 없는 판별 실험. 학습용 항차")
    (rd / "metrics.json").write_text(json.dumps(m, indent=1))

# PWW-DISCLOSURE: exp-039p 뒤 개발 시드에서 규칙 soft 의 무게중심이 나쁜 것을 보고 균형을 비용에 넣었고, 규칙 softbal·keep 도 그때 더했다. 등록: paper/targets/prereg-exp-040.md
"""exp-040: 고친 문제(새로 실을 화물만, 용량 안, 못 놓는 화물만 건너뜀)에서 다시 배운 정책과 규칙을 비교하고, 학습이 지는 원인을 가른다.

원인 후보 셋을 켜고 끈다(2×2×2, PPO). 원고의 GRPO 는 원고 설정 그대로 한 칸을 둔다.
  goal   paper: 원고의 보상, 할인 0.99      cost: 보고하는 비용 그대로, 할인 없음
  see    bay: 원고의 관측(베이 요약)        full: 열마다의 내용, 규칙이 보는 값, 남은 화물의 개수(순서는 모른다)
  start  zero: 무작위 초기화                 rule: 개발 시드에서 고른 규칙을 흉내 낸 뒤 시작
비용 C = 20×미적재 + overstow + 2×화물 수×|무게중심|. 배 여러 척을 한꺼번에 모의한다(selftest 가 원래 환경과 대조).
usage: p33_relearn.py [--smoke] | selftest
"""
import json
import os
import sys
import time
from itertools import product
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p31_giveorder as Q  # noqa: E402
from p15_skip_eval import SkipEnv  # noqa: E402

P, O, B = Q.P, Q.O, Q.B
import p2_budget as P2  # noqa: E402

CONDS = (("desc", 184), ("rand", 144), ("rand", 184))
SETS = {"dev": ("VSLow1", "VSLow3"), "held": ("VSLow2",), "med": ("VSMed1", "VSMed2", "VSMed3")}
FIRST = {"dev": 930000, "held": 960000, "med": 960000}
RULES = ("tight", "avoid", "soft", "reserve", "softbal", "keep", "podbin")
ARMS = [("ppo", *f) for f in product(("paper", "cost"), ("bay", "full"), ("zero", "rule"))] + [("grpo", "paper", "bay", "zero")]
N, SEEDS, EPISODES, DEMOS, WS = 64, range(8), (0, 2400, 24000), 1024, 2.0
NENV, PROCS, BOOT = 16, 36, 5000
CI = [100 * 0.05 / 3 / 2, 100 - 100 * 0.05 / 3 / 2]     # 조건 3개를 보정한 98.33% 구간


# ---- 문제: 화물 배열과 순서 ----
class Lists:
    """학습 항차를 뽑는다. 뽑는 방법은 환경과 같다(목록에서 비복원 추출, 선적항 순, 항구 안은 order). 용량을 넘으면 다시 뽑는다."""

    def __init__(self, names, order, mc):
        self.order, self.mc, self.L = order, mc, []
        for k in range(len(names)):
            P.P24.TRAIN_LISTS = names
            e, pool, _, _ = P.P24.make(mc, k)
            self.L.append((pool, np.array([c.pol for c in e.ll.containers]), max(e.ll.n_ports, 1), e.maxW))
        self.pos, self.reef = e._bay_pos, np.array([b in e.reefer_set for b in range(B.BAYS)])

    def draw(self, rng):
        while True:
            pool, pol, ports, w = self.L[rng.integers(len(self.L))]
            i = rng.choice(len(pool), self.mc, replace=False); q = pool[i]
            if fits(q, self.reef):
                j = O.shuffle(q, pol[i], self.order, rng)
                return q[j], pol[i][j], ports, w


def fits(q, reef):
    return q[:, 1].sum() <= Q.CAP and (q[:, 1] * q[:, 2]).sum() <= Q.CAP * reef.mean()


def fixed(name, order, mc, n, first=None):
    """평가 항차 n 개(시드 순서대로, 용량을 넘는 것은 버린다)."""
    out, s, names = [], FIRST[name] if first is None else first, SETS[name]
    while len(out) < n:
        q, port, pos, reef = P.voyage(names, mc, s)
        if fits(q, reef):
            i = O.shuffle(q, port, order, np.random.default_rng([O.SEED, s]))
            ll = B.load_lls((names[s % len(names)],))[0]
            out.append((q[i], port[i], max(ll.n_ports, 1), max(t.weight for t in ll.types.values())))
        s += 1
    return out, pos, reef, s - (FIRST[name] if first is None else first) - n


# ---- 여러 척 모의 ----
class Fleet(B.Batch):
    """항차 R 개를 나란히 싣는다. 못 놓는 화물은 건너뛰고 미적재로 센다."""

    def __init__(self, pos, reef, R):
        super().__init__(pos, reef, R)
        self.R = R; self.t = np.zeros(R, int); self.v = [None] * R

    def start(self, r, voy):
        q, pol, ports, w = voy
        for k in ("h", "top", "less", "mom", "over", "unpl"):
            getattr(self, k)[r] = 0
        if self.v[0] is None:
            n = len(q)
            self.q, self.pol = np.zeros((self.R, n + 1, 4)), np.zeros((self.R, n + 1))
            self.rem, self.cold, self.scale = np.zeros((self.R, n + 1, 2, P.NP)), np.zeros((self.R, n + 1)), np.ones((self.R, 2))
        self.v[r] = voy; self.t[r] = 0
        self.q[r, :-1], self.pol[r, :-1], self.scale[r] = q, pol, (ports, w)
        self.rem[r, :-1] = remaining(q, pol)
        self.cold[r, :-1] = (q[:, 1] * q[:, 2])[::-1].cumsum()[::-1]      # 이 화물부터 남은 냉동 TEU

    @property
    def n(self):
        return self.q.shape[1] - 1

    def now(self, x):
        return x[np.arange(self.R), self.t]

    def see(self):
        """지금 화물로 앞으로 나아가며 못 놓는 화물을 센다. 건너뛴 수를 돌려준다."""
        skip = np.zeros(self.R, int)
        while True:
            c = self.now(self.q); live = self.t < self.n
            self.lk = self.look(np.where(live[:, None], c, [1., 1, 0, 1]))
            bad = live & ~self.lk[0].any(1)
            if not bad.any():
                return skip
            self.t[bad] += 1; self.unpl[bad] += 1; skip += bad

    def put(self, a):
        """끝나지 않은 배에만 놓는다. 이번에 생긴 overstow 를 돌려준다."""
        ok, j, blk, _ = self.lk; r = np.flatnonzero(self.t < self.n); b = a[r]
        assert ok[r, b].all(), "마스크 밖의 베이"
        c = self.now(self.q)[r]; k = j[r, b]; pod = c[:, 0].astype(int)
        self.over[r] += blk[r, b]; self.h[r, b, k] += c[:, 1].astype(int); self.top[r, b, k] = pod
        self.less[r, b, k] += np.arange(B.MAX_POD + 2) > pod[:, None]
        self.mom[r, 0] += c[:, 3] * self.pos[b]; self.mom[r, 1] += c[:, 3]; self.t[r] += 1
        out = np.zeros(self.R); out[r] = blk[r, b]
        return out

    def lcg(self):
        return np.abs(self.mom[:, 0] / np.maximum(self.mom[:, 1], 1e-9))

    def rule(self, name):
        """규칙의 베이. 정렬 키는 tight 의 것(재취급 1000, 양하항 차이 10, 무게중심 1)에 냉동 베이 벌점을 더한 것이다."""
        ok, _, blk, k = self.lk; c = self.now(self.q)
        if name == "podbin":        # 원고의 비교 규칙: 양하항 mod 베이 수, 막히면 가장 앞 베이
            a = c[:, 0].astype(int) % B.BAYS
            return np.where(ok[np.arange(self.R), a], a, ok.argmax(1))
        if name == "tight":
            return k.argmin(1)
        dry = c[:, 2] == 0
        if name in ("reserve", "keep"):     # 남은 냉동 화물의 자리가 모자랄 때만
            dry &= (B.TIERS - self.h[:, self.reef_ok]).sum((1, 2)) - c[:, 1] < self.now(self.cold)
        if name in ("softbal", "keep"):     # 재취급, 냉동 자리, 무게중심 순
            m = np.abs(self.mom[:, :1] + c[:, 3:] * self.pos) / (self.mom[:, 1:] + c[:, 3:])
            k = np.where(ok, 1000. * blk + 100 * m, np.inf)
        return (k + (500. if name in ("soft", "softbal", "keep") else 1e6) * (dry[:, None] & self.reef_ok)).argmin(1)

    def obs(self, see):
        c, live, i = self.now(self.q), self.t < self.n, np.arange(self.R)
        pod, room = c[:, 0].astype(int), B.TIERS - self.h
        if see == "full":
            ok, j, blk, _ = self.lk
            top = np.take_along_axis(self.top, j[..., None], -1)[..., 0]; h = np.take_along_axis(self.h, j[..., None], -1)[..., 0]
            m = (self.mom[:, :1] + c[:, 3:] * self.pos) / np.maximum(self.mom[:, 1:] + c[:, 3:], 1e-9)
            b = np.stack([ok, np.minimum(blk, 10) / 10, (top - c[:, :1]) / 13, top == 0, h / B.TIERS, m, np.abs(m), np.broadcast_to(self.reef_ok, ok.shape)], -1)
            b = np.concatenate([b, self.top / 13, self.h / B.TIERS, self.less[i, :, :, pod] > 0], -1)
            g = [c[:, :1] / 13, c[:, 1:2] / 2, c[:, 2:3], c[:, 3:] / 30, self.t[:, None] / self.n, self.rem[i, self.t].reshape(self.R, -1) / 20,
                 self.now(self.cold)[:, None] / 80, room[:, self.reef_ok].sum((1, 2))[:, None] / 80, room.sum((1, 2))[:, None] / Q.CAP]
            return np.concatenate([*g, b.reshape(self.R, -1)], 1).astype(np.float32)
        (ports, w), pol = self.scale.T, self.now(self.pol)
        f = np.stack([pol / ports, pod / ports, (pod - pol) / ports, c[:, 1] / 2, c[:, 3] / w, c[:, 2]], 1)
        cnt = self.less[..., -1].sum(-1); used = 1 - room.sum(-1) / (B.STACKS * B.TIERS)
        mean = (cnt[..., None] - self.less.sum(2))[..., 1:].sum(-1) / np.maximum(cnt, 1)      # Σ_p #(양하항 ≥ p) = 양하항의 합
        b = np.stack([1 - used, used, mean / ports[:, None], self.less[i, :, :, pod].any(-1), np.broadcast_to(self.reef_ok, used.shape)], -1)
        return np.concatenate([f * live[:, None], b.reshape(self.R, -1)], 1).astype(np.float32)


def remaining(q, pol):
    """remaining[t] = t 번째 화물 뒤에 남은 (같은 선적항, 뒤 선적항) × 양하항 개수. P.remaining 과 같은 값을 한 번에 센다."""
    x = np.eye(P.NP)[q[:, 0].astype(int)]
    after = lambda y: y[::-1].cumsum(0)[::-1] - y
    same = sum((pol == u)[:, None] * after(x * (pol == u)[:, None]) for u in np.unique(pol))
    return np.stack([same, after(x) - same], 1)


def reward(goal, n, blk, skip, end, lcg):
    """paper 는 원래 환경의 보상과 같다. cost 의 합은 -C/n 이다."""
    return -(blk + (2 if goal == "paper" else P.W_UNPL) * skip) / n + end * ((goal == "paper") - WS * lcg)


# ---- 학습 ----
def make_vec(lists, goal, see, seed):
    from gymnasium import spaces
    from stable_baselines3.common.vec_env import VecEnv

    class Env(VecEnv):
        def __init__(self):
            self.rng, self.f = np.random.default_rng(seed), Fleet(lists.pos, lists.reef, NENV)
            for r in range(NENV):
                self.f.start(r, lists.draw(self.rng))
            self.f.see(); d = self.f.obs(see).shape[1]
            super().__init__(NENV, spaces.Box(-np.inf, np.inf, (d,), np.float32), spaces.Discrete(B.BAYS))

        def reset(self):
            return self.f.obs(see)

        def step_async(self, a):
            self.a = a

        def step_wait(self):
            f = self.f; blk = f.put(self.a); skip = f.see(); end = f.t >= f.n
            r = reward(goal, f.n, blk, skip, end, f.lcg())
            for k in np.flatnonzero(end):
                f.start(k, lists.draw(self.rng))
            if end.any():
                f.see()
            return f.obs(see), r.astype(np.float32), end, [{} for _ in range(NENV)]

        def env_method(self, name, *a, indices=None, **k):
            assert name == "action_masks"
            return list(self.f.lk[0])

        def has_attr(self, name):
            return name == "action_masks"

        def get_attr(self, name, indices=None):
            return [None] * NENV

        def set_attr(self, *a, **k): ...
        def env_is_wrapped(self, *a, **k): return [False] * NENV
        def close(self): ...
    return Env()


def sail(voys, pos, reef, act, keep=None):
    """항차들을 한꺼번에 끝까지 싣는다. 항차마다 (미적재, overstow, |무게중심|). keep 을 주면 (관측, 마스크, 행동, 차단, 건너뜀)을 쌓는다."""
    f = Fleet(pos, reef, len(voys))
    for r, v in enumerate(voys):
        f.start(r, v)
    skip = f.see()
    while (f.t < f.n).any():
        live = f.t < f.n; a = act(f); m = f.lk[0]
        x = keep and (f.obs(keep[0]), m)
        blk = f.put(a); skip = f.see()
        if keep:
            keep[1].append((*x, a, blk, skip, live, f.t >= f.n, f.lcg()))
    return np.stack([f.unpl, f.over, f.lcg()], 1).astype(float)


def clone(model, lists, goal, see, rule, seed, epochs=10):
    """규칙의 시연 DEMOS 항차로 정책을, 그 뒤 얻는 보상의 합으로 가치 함수를 맞춘다."""
    import torch
    rng, keep = np.random.default_rng([seed, 7]), (see, [])
    sail([lists.draw(rng) for _ in range(DEMOS)], lists.pos, lists.reef, lambda f: f.rule(rule), keep)
    x, m, a, blk, skip, live, end, lcg = map(np.stack, zip(*keep[1]))
    r = reward(goal, lists.mc, blk, skip, end & live, lcg) * live
    g = np.zeros_like(r); z = 0
    for t in reversed(range(len(r))):
        g[t] = z = r[t] + model.gamma * z
    x, m, a, g = (torch.as_tensor(v[live]) for v in (x, m, a, g.astype(np.float32)))
    opt = torch.optim.Adam(model.policy.parameters(), lr=1e-3)
    for _ in range(epochs):
        for b in torch.as_tensor(rng.permutation(len(a))).split(512):
            v, lp, _ = model.policy.evaluate_actions(x[b], a[b], action_masks=m[b])
            loss = -lp.mean() + .5 * (v.flatten() - g[b]).pow(2).mean()
            opt.zero_grad(); loss.backward(); opt.step()


class Group:
    """원고의 GRPO 가 쓰는 _collect 자리에 들어간다. 같은 항차 GSIZE 척을 한꺼번에 모의해 두고 하나씩 내준다. 갱신은 p2_budget 의 것 그대로다."""

    def __init__(self, lists):
        self.lists, self.out = lists, []

    def run(self, net, inst):
        import torch
        G, voy = P2.GSIZE, self.lists.draw(np.random.default_rng(inst)); f = Fleet(self.lists.pos, self.lists.reef, G)
        for r in range(G):
            f.start(r, voy)
        f.see(); tr, R = [[] for _ in range(G)], np.zeros(G)
        while (f.t < f.n).any():
            o, m, live = f.obs("bay"), f.lk[0], f.t < f.n
            with torch.no_grad():
                d = torch.distributions.Categorical(logits=torch.where(torch.as_tensor(m | ~live[:, None]), net.logits(torch.as_tensor(o)), torch.tensor(P2.G.NEG)))
                a = d.sample(); lp = d.log_prob(a).numpy(); a = a.numpy()
            blk = f.put(a); skip = f.see()
            R += live * reward("paper", f.n, blk, skip, (f.t >= f.n) & live, f.lcg())
            for r in np.flatnonzero(live):
                tr[r].append((o[r], int(a[r]), m[r], float(lp[r])))
        self.out = list(zip(tr, R))

    def collect(self, net, inst):
        if not self.out:
            self.run(net, inst)
        return self.out.pop()


def order_env(order, mc, seed):
    """점검용 한 척 환경: 원래 환경에 새로 실을 화물, 용량 안, 순서, 건너뛰기만 더했다."""
    class E(SkipEnv):
        def _reset_state(self):
            while True:
                super()._reset_state()
                T = self.ll.types
                q = np.array([(c.pod, 2 if T[c.type_id].length == 40 else 1, self._is_reefer(c), T[c.type_id].weight) for c in self.queue], float)
                if fits(q, np.array([b in self.reefer_set for b in range(B.BAYS)])):
                    break
            i = O.shuffle(q, np.array([c.pol for c in self.queue]), order, self._rng)
            self.queue = [self.queue[k] for k in i]
    return E(B.Vessel("VS_p33", B.BAYS, B.STACKS, B.TIERS, .1, []), B.load_lls(SETS["dev"]), max_containers=mc,
             reward_weights=B.RewardWeights(stability=WS), rotation="random", seed=seed)


def train(a):
    (order, mc), (algo, goal, see, start), seed, rule, n, episodes, rd = a
    import torch
    torch.set_num_threads(1)
    lists, t0, out, used = Lists(SETS["dev"], order, mc), time.perf_counter(), [], 0.0
    test = {k: fixed(k, order, mc, n) for k in SETS}
    tag = f"{order}{mc}_{algo}_{goal}_{see}_{start}_s{seed}"

    def snap(ep, act):
        out.append(dict(episodes=ep, train_s=used, runs={k: sail(v, pos, reef, act).tolist() for k, (v, pos, reef, _) in test.items()}))

    if algo == "grpo":
        P2.G._collect = Group.collect
        torch.manual_seed(seed); rng, d = np.random.default_rng(seed), 6 + 5 * B.BAYS
        net = P2.G.MlpPolicy(d, B.BAYS); opt = torch.optim.Adam(net.parameters(), lr=3e-4); done = 0

        def act(f):
            with torch.no_grad():
                return np.where(f.lk[0], net.logits(torch.as_tensor(f.obs("bay"))).numpy(), -np.inf).argmax(1)
        for ep in episodes:
            t = time.perf_counter(); P2.grpo_steps(net, lambda s: Group(lists), rng, opt, (ep - done) // (P2.GROUPS * P2.GSIZE)); used += time.perf_counter() - t
            done = ep; snap(ep, act)
        torch.save(net.state_dict(), rd / "models" / f"{tag}.pt")
    else:
        from sb3_contrib import MaskablePPO
        model = MaskablePPO("MlpPolicy", make_vec(lists, goal, see, seed), seed=seed, n_steps=2048 // NENV, batch_size=256, device="cpu",
                            gamma=.99 if goal == "paper" else 1., policy_kwargs=dict(net_arch=[128, 128], activation_fn=torch.nn.Tanh))

        def act(f):
            with torch.no_grad():
                return model.policy.get_distribution(torch.as_tensor(f.obs(see)), f.lk[0]).mode().numpy()
        if start == "rule":
            clone(model, lists, goal, see, rule, seed)
        used = time.perf_counter() - t0
        for ep in episodes:
            t = time.perf_counter()
            if ep:
                model.learn(ep * mc - model.num_timesteps, reset_num_timesteps=False)
            used += time.perf_counter() - t; snap(ep, act)
        model.save(rd / "models" / f"{tag}.zip")
    r = dict(cond=f"{order}{mc}", arm="_".join((algo, goal, see, start)), seed=seed, ckpts=out)
    (rd / "jobs" / f"{tag}.json").write_text(json.dumps(r))      # 끊겨도 끝난 학습은 남는다
    return r


# ---- 집계 ----
def total(x, mc):
    """항차마다의 C. x: ... × (미적재, overstow, |무게중심|)"""
    return np.asarray(x) @ (P.W_UNPL, 1., WS * mc)


def rules_job(a):
    (order, mc), name, n = a
    v, pos, reef, dropped = fixed(name, order, mc, n)
    return f"{order}{mc}", name, dropped, {r: sail(v, pos, reef, lambda f: f.rule(r)).tolist() for r in RULES}


def summary(raw, rules, episodes, seeds):
    m, rng = {}, np.random.default_rng(0)
    for order, mc in CONDS:
        c = f"{order}{mc}"; R = {k: {r: np.array(x) for r, x in rules[c, k].items()} for k in SETS}
        A = {k: {"_".join(a): np.array([[j["ckpts"][e]["runs"][k] for e in range(len(episodes))] for s in seeds
                                        for j in raw if (j["cond"], j["arm"], j["seed"]) == (c, "_".join(a), s)]) for a in ARMS} for k in SETS}   # 시드 × 시점 × 항차 × 3
        best = min(RULES, key=lambda r: total(R["dev"][r], mc).mean())
        top = min((a for a in A["dev"] if a.startswith("ppo")), key=lambda a: total(A["dev"][a][:, -1], mc).mean())
        m[f"{c}_best_rule"], m[f"{c}_best_arm"] = RULES.index(best), ["_".join(a) for a in ARMS].index(top)
        for k in SETS:
            for who, x in [*R[k].items(), *((f"{a}_ep{e}", v[:, i]) for a, v in A[k].items() for i, e in enumerate(episodes))]:
                y = x.reshape(-1, 3).mean(0)
                m |= {f"{c}_{k}_{who}_{q}": float(z) for q, z in zip(("unplaced", "overstow", "lcg", "C"), (*y, total(x, mc).mean()))}
        for k in ("held", "med"):
            C = {a: total(v, mc) for a, v in A[k].items()}; b = total(R[k][best], mc); n = len(b)      # 시드 × 시점 × 항차
            draws = [(rng.integers(0, len(seeds), len(seeds)), rng.integers(0, n, n)) for _ in range(BOOT)]

            def put(key, D):
                """D: 시드 × 항차. 시드와 항차를 함께 재표집한다."""
                q = np.percentile([D[np.ix_(s, i)].mean() for s, i in draws], CI)
                m[f"{c}_{k}_{key}"], m[f"{c}_{k}_{key}_ci"] = float(D.mean()), q.tolist()
                return q[0]
            old, g = "ppo_paper_bay_zero", lambda *f: "ppo_" + "_".join(f)
            low = put("gain", b - C[top][:, -1])
            m[f"{c}_{k}_W"] = int(low > 0 and m[f"{c}_{k}_gain"] >= .1 * b.mean() and m[f"{c}_{k}_gain"] >= 1)
            for a in (old, "grpo_paper_bay_zero"):
                put(f"gap_{a}", C[a][:, -1] - b)
            gap = m[f"{c}_{k}_gap_{old}"]; F = (("paper", "cost"), ("bay", "full"), ("zero", "rule"))
            for i, name in enumerate(("goal", "see", "start")):
                rest = list(product(*(F[:i] + F[i + 1:])))
                low = put(f"effect_{name}", sum(C[g(*r[:i], F[i][0], *r[i:])][:, -1] - C[g(*r[:i], F[i][1], *r[i:])][:, -1] for r in rest) / len(rest))
                m[f"{c}_{k}_cause_{name}"] = int(low > 0 and gap > 0 and m[f"{c}_{k}_effect_{name}"] >= .25 * gap)
            for s in F[1]:
                put(f"clone_{s}", sum(C[g(o, s, "rule")][:, 0] for o in F[0]) / 2 - b)
                for o in F[0]:
                    put(f"drift_{o}_{s}", C[g(o, s, "rule")][:, -1] - C[g(o, s, "rule")][:, 0])
    return m


# ---- 점검 ----
def check(order):
    """여러 척 모의가 원래 환경(한 척)과 관측·마스크·보상·결과까지 같은지, 규칙이 exp-039p 와 같은지 본다."""
    mc = 184; e = order_env(order, mc, 0); R = 6; f = Fleet(e._bay_pos, np.array([b in e.reefer_set for b in range(B.BAYS)]), R)
    envs, obs = [order_env(order, mc, 0) for _ in range(R)], []
    for r, x in enumerate(envs):
        obs.append(x.reset(seed=r)[0]); T = x.ll.types
        q = np.array([(c.pod, 2 if T[c.type_id].length == 40 else 1, x._is_reefer(c), T[c.type_id].weight) for c in x.queue], float)
        pol = np.array([c.pol for c in x.queue]); f.start(r, (q, pol, x.P, x.maxW))
        assert (np.diff(pol) >= 0).all() and fits(q, f.reef_ok) and np.allclose(remaining(q, pol), P.remaining(q, pol))
        assert (np.diff(pol * 100 + O.ORDERS[order] * q[:, 0]) >= 0).all() and all(c.placement is None for c in x.queue)
    f.see(); rng, ret, mine, done = np.random.default_rng(0), np.zeros(R), np.zeros(R), np.zeros(R, bool)
    while not done.all():
        o, a = f.obs("bay"), np.zeros(R, int)
        for r in np.flatnonzero(~done):
            assert np.allclose(o[r], obs[r], atol=1e-5) and (f.lk[0][r] == envs[r].action_masks()).all()
            assert f.rule("podbin")[r] == P2.RULES["podbin"](envs[r], envs[r].action_masks(), None)
            a[r] = rng.choice(np.flatnonzero(f.lk[0][r]))
        was = done.copy(); blk = f.put(a); skip = f.see(); end = (f.t >= f.n) & ~was; mine += reward("paper", mc, blk, skip, end, f.lcg())
        for r in np.flatnonzero(~was):
            obs[r], x, done[r], _, info = envs[r].step(int(a[r])); ret[r] += x
            if done[r]:
                assert (info["overstow"], mc - info["placed"]) == (f.over[r], f.unpl[r]) and abs(abs(info["lcg"]) - f.lcg()[r]) < 1e-9
        assert (done == (f.t >= f.n)).all()
    assert np.allclose(ret, mine) and f.unpl.sum() > 0, "건너뛴 화물이 있는 항차가 있어야 점검이 된다"
    v, pos, reef, _ = fixed("dev", order, mc, 8); s, k = 930000, 0
    while k < 8:
        if Q.fits((mc, s)):
            x = Q.load(mc, s, order)
            for r in Q.RULES:
                if k == 0:
                    check.r = {**getattr(check, "r", {}), r: sail(v, pos, reef, lambda g: g.rule(r))}
                assert Q.sail(*x, order, r)[:2] == (check.r[r][k, 1], check.r[r][k, 0]), (r, s)
            k += 1
        s += 1


def selftest():
    with get_context("fork").Pool(2) as p:
        p.map(check, ("rand", "desc"))
    # 보상 cost 의 합은 -C/n, full 관측의 남은 화물은 순서를 담지 않는다
    v, pos, reef, _ = fixed("dev", "rand", 184, 2); keep = ("full", [])
    x = sail(v, pos, reef, lambda f: f.rule("podbin"), keep)
    r = sum(reward("cost", 184, b, s, e & l, g) * l for _, _, _, b, s, l, e, g in keep[1])
    assert np.allclose(r, -total(x, 184) / 184) and x[:, 0].sum() > 0
    f, h = (Fleet(pos, reef, 1) for _ in range(2)); q, pol, *w = v[0]; i = np.r_[0, len(q) - 1:0:-1] if len(set(pol)) == 1 else np.r_[0, 1 + O.shuffle(q[1:], pol[1:], "rand", np.random.default_rng(5))]
    f.start(0, (q, pol, *w)); h.start(0, (q[i], pol[i], *w)); f.see(); h.see()
    assert np.allclose(f.obs("full"), h.obs("full"))
    # GRPO 의 한 묶음은 같은 항차이고, 돌려준 합이 원고의 보상이다
    import torch
    torch.manual_seed(0); g, net = Group(Lists(SETS["dev"], "rand", 144)), P2.G.MlpPolicy(46, B.BAYS)
    x = [g.collect(net, 3) for _ in range(P2.GSIZE)]
    assert not g.out and all(np.allclose(t[0][0], x[0][0][0][0]) for t, _ in x) and len({R for _, R in x}) > 1 and all(m[a] for t, _ in x for _, a, m, _ in t)
    # 집계: 배운 정책이 규칙보다 5 싸고 원인 goal 만 효과가 있는 가짜 자료
    X = lambda c: [[0, c, 0.]] * 4
    raw = [dict(cond=f"{o}{mc}", arm="_".join(a), seed=s, ckpts=[dict(runs={k: X(30 if a[1] == "paper" else 5) for k in SETS})] * 2) for o, mc in CONDS for a in ARMS for s in range(2)]
    m = summary(raw, {(f"{o}{mc}", k): {r: X(10) for r in RULES} for o, mc in CONDS for k in SETS}, (0, 1), range(2))
    assert m["rand184_held_W"] == 1 and m["rand184_held_gain"] == 5 and m["rand184_held_cause_goal"] == 1 and m["rand184_held_cause_see"] == 0
    print("selftest ok")


def main(smoke):
    rd = Path(os.environ["PWW_RESULT_DIR"]); (rd / "jobs").mkdir(parents=True, exist_ok=True); (rd / "models").mkdir(exist_ok=True)
    n, seeds, episodes = (4, range(1), (0, 60)) if smoke else (N, SEEDS, EPISODES)
    sets = SETS
    if smoke:       # 배선 점검은 개발 시드만 쓴다
        FIRST.update(held=931000, med=931000)
    with get_context("fork").Pool(PROCS) as p:
        rr = p.map(rules_job, [(c, k, n) for c in CONDS for k in sets], chunksize=1)
        rules = {(c, k): x for c, k, _, x in rr}
        teach = {(o, mc): min(RULES, key=lambda r: total(rules[f"{o}{mc}", "dev"][r], mc).mean()) for o, mc in CONDS}
        jobs = [(c, a, s, teach[c], n, episodes, rd) for a in ARMS[::-1] for c in CONDS for s in seeds]
        raw = []
        for i, r in enumerate(p.imap_unordered(train, jobs, chunksize=1), 1):
            raw.append(r); print(f"PWW_PROGRESS {i}/{len(jobs)}", flush=True)
    (rd / "raw.json").write_text(json.dumps(dict(raw=raw, rules=[[*k, v] for k, v in rules.items()])))
    m = summary(raw, rules, episodes, seeds)
    m.update({f"dropped_{c}_{k}": d for c, k, d, _ in rr}, sota_axes_na="원인 진단과 규칙 비교. 외부 방법과의 비교가 아니다")
    (rd / "metrics.json").write_text(json.dumps(m, indent=1))


if __name__ == "__main__":
    selftest() if "selftest" in sys.argv else main("--smoke" in sys.argv)

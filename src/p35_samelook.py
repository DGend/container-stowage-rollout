# PWW-DISCLOSURE: exp-039p·040·041d 를 본 뒤 설계했다. 정책은 exp-040 이 저장한 것이고 다시 학습하지 않는다. 등록: paper/targets/prereg-exp-042.md
"""exp-042: 같은 내다보기를 규칙과 배운 정책에 똑같이 얹어, 학습의 몫과 정보의 몫을 가르고 해결책을 처음 보는 항차에서 확인한다.

팔  rule·policy: 그대로.  gate_rule·gate_policy: 남은 화물을 M 번 섞어 끝까지 모의하고, 이득이 표준오차의 Z 배를 넘을 때만 바탕의 선택을 벗어난다.
    switch: 규칙을 따르다가, 정책으로 끝까지 갈 때의 이득이 같은 문턱을 넘는 결정에서만 정책의 선택을 쓴다.
usage: p35_samelook.py [--smoke] | selftest | time
"""
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p33_relearn as X  # noqa: E402

CONDS = {"rand144": ("rand", 144, "keep", "cost_full_rule"), "rand184": ("rand", 184, "soft", "cost_full_zero"),
         "desc184": ("desc", 184, "keep", "cost_full_zero")}      # exp-040 이 개발 시드에서 고른 규칙과 정책
NEW = ("VMMed1", "VLHigh1", "VLMed1", "VMMed3")   # 축소 환경에서 쓴 적이 없고, 평가한 목록이나 서로와 10% 넘게 겹치지 않는 목록
SEEN = ("VSLow1", "VSLow3")                                           # 학습한 목록
FIRST, N, SEEDS, M, Z, W = 970000, 36, range(8), 16, 2., X.WS
MODELS = Path(__file__).resolve().parents[1] / "result/exp-040-relearn/models"
ARMS = ("rule", "gate_rule", "policy", "gate_policy", "switch")
MAIN = {"learn": ("gate_rule", "gate_policy"), "solve": ("rule", "gate_policy")}     # 앞 − 뒤 > 0 이면 뒤가 낫다
REPORT = {"gate": ("rule", "gate_rule"), "plain": ("rule", "policy"), "switch": ("rule", "switch"), "info": ("policy", "gate_rule")}
CI = [100 * 0.05 / 4 / 2, 100 - 100 * 0.05 / 4 / 2]     # 조건 2개 × 대비 2개를 보정한 98.75% 구간
X.SETS.update({n: (f"../Vessel_{n[1]}/{n}",) for n in NEW + SEEN})


def policy(cond, seed):
    """저장된 PPO 의 결정적 선택을 numpy 로 옮긴 것. 자체 점검이 원래 모델과 대조한다."""
    from sb3_contrib import MaskablePPO
    order, mc, _, arm = CONDS[cond]
    s = {k: v.numpy() for k, v in MaskablePPO.load(MODELS / f"{order}{mc}_ppo_{arm}_s{seed}.zip", device="cpu").policy.state_dict().items()}
    L = [(s[f"{k}.weight"].T, s[f"{k}.bias"]) for k in ("mlp_extractor.policy_net.0", "mlp_extractor.policy_net.2", "action_net")]

    def act(f):
        x = f.obs("full")
        for w, b in L[:2]:
            x = np.tanh(x @ w + b)
        return np.where(f.lk[0], x @ L[2][0] + L[2][1], -np.inf).argmax(1)
    return act


class Sim(X.Fleet):
    """항차 하나의 지금 상태를 len(F)×copies 척으로 늘리고, 뒤에 올 화물만 표본 F 로 바꾼 것."""

    def __init__(self, f, F, copies):
        super().__init__(f.pos, f.reef_ok, len(F) * copies)
        t, tile = f.t[0], lambda x: np.concatenate([x] * copies)
        for k in ("h", "top", "less", "mom", "over", "unpl"):
            setattr(self, k, np.repeat(getattr(f, k), self.R, 0))
        self.off, self.tot, end = t, f.n, lambda x: np.concatenate([x, np.zeros_like(x[:1])])
        q = [np.concatenate([f.q[0, t:t + 1], a]) for a, _ in F]; pol = [np.r_[f.pol[0, t], b] for _, b in F]
        self.q, self.pol, self.scale = tile([end(a) for a in q]), tile([end(b) for b in pol]), np.repeat(f.scale, self.R, 0)
        self.rem = tile([end(X.remaining(a, b)) for a, b in zip(q, pol)])
        self.cold = tile([end((a[:, 1] * a[:, 2])[::-1].cumsum()[::-1]) for a in q])

    def obs(self, see):
        o = super().obs(see); o[:, 4] = (self.t + self.off) / self.tot      # 진행률은 원래 항차의 것
        return o

    def finish(self, a, act, w):
        """첫 화물을 a 에 놓고 나머지는 act 로 끝까지 싣는다. 배마다의 C."""
        self.see(); self.put(a); self.see()
        while (self.t < self.n).any():
            self.put(act(self)); self.see()
        return X.P.W_UNPL * self.unpl + self.over + w * self.tot * self.lcg()


def futures(f, order, rng):
    t = f.t[0]; q, pol = f.q[0, t + 1:-1], f.pol[0, t + 1:-1]
    return [(q[i], pol[i]) for i in (X.O.shuffle(q, pol, order, rng) for _ in range(M))]


def clear(gain, z):
    """gain: 후보 × 표본. 평균이 0 과 표준오차의 z 배를 모두 넘는 가장 좋은 후보, 없으면 None."""
    mean = gain.mean(1); i = int(mean.argmax())
    return i if mean[i] > max(0, z * gain[i].std(ddof=1) / M ** .5) else None


def gate(f, act, order, rng, w=W, z=Z):
    a, ok = int(act(f)[0]), f.lk[0][0]
    if ok.sum() < 2 or f.t[0] >= f.n - 1:
        return a
    F = futures(f, order, rng); base = Sim(f, F, 1).finish(np.full(M, a), act, w)
    if base.mean() <= (X.P.W_UNPL * f.unpl + f.over)[0]:        # 더 줄일 비용이 없다
        return a
    cand = np.array([b for b in np.flatnonzero(ok) if b != a])
    i = clear(base - Sim(f, F, len(cand)).finish(np.repeat(cand, M), act, w).reshape(-1, M), z)
    return a if i is None else int(cand[i])


def switch(f, rule, act, order, rng):
    a, b = int(rule(f)[0]), int(act(f)[0])
    if a == b or f.t[0] >= f.n - 1:
        return a
    F = futures(f, order, rng); go = lambda x, g: Sim(f, F, 1).finish(np.full(M, x), g, W)
    return a if clear((go(a, rule) - go(b, act))[None], Z) is None else b


def sail(voy, pos, reef, pick):
    """항차 하나. (미적재, overstow, |무게중심|, 결정당 초)"""
    f, t0 = X.Fleet(pos, reef, 1), time.perf_counter(); f.start(0, voy); f.see()
    while f.t[0] < f.n:
        f.put(np.array([pick(f)])); f.see()
    return [int(f.unpl[0]), int(f.over[0]), float(f.lcg()[0]), (time.perf_counter() - t0) / f.n]


def job(a):
    cond, name, i, seeds, first, n = a
    order, mc, rule, _ = CONDS[cond]; v, pos, reef, drop = X.fixed(name, order, mc, n, first)
    r = lambda f: f.rule(rule)
    fresh = lambda: np.random.default_rng([X.O.SEED, first, i, 42])      # 팔마다 같은 난수에서 시작한다
    go = lambda pick: sail(v[i], pos, reef, pick)
    out = {"rule": [go(lambda f: r(f)[0])]}
    g = fresh(); out["gate_rule"] = [go(lambda f: gate(f, r, order, g))]
    for s in seeds:
        p = policy(cond, s)
        out.setdefault("policy", []).append(go(lambda f: p(f)[0]))
        g = fresh(); out.setdefault("gate_policy", []).append(go(lambda f: gate(f, p, order, g)))
        g = fresh(); out.setdefault("switch", []).append(go(lambda f: switch(f, r, p, order, g)))
    return dict(cond=cond, name=name, i=i, dropped=drop, out=out)


# ---- 집계 ----
def summary(raw, groups):
    m, rng = {}, np.random.default_rng(0)
    for c in dict.fromkeys(j["cond"] for j in raw):
        mc = CONDS[c][1]
        for g, names in groups.items():
            V = {(j["name"], j["i"]): j["out"] for j in raw if j["cond"] == c and j["name"] in names}
            n, S = 1 + max(i for _, i in V), max(len(o["policy"]) for o in V.values())
            A = {k: np.array([[np.broadcast_to(V[x, i][k], (S, 4)) for i in range(n)] for x in names], float) for k in ARMS}      # 목록 × 항차 × 학습 시드 × 4
            C = {k: a[..., :3] @ (X.P.W_UNPL, 1., W * mc) for k, a in A.items()}
            for k, a in A.items():
                m |= {f"{c}_{g}_{k}_{q}": float(x) for q, x in zip(("unplaced", "overstow", "lcg", "decision_s", "C"), (*a.mean((0, 1, 2)), C[k].mean()))}
            L = len(names); draws = [(rng.integers(0, L, L), rng.integers(0, n, (L, n)), rng.integers(0, S, S)) for _ in range(X.BOOT)]

            def put(key, D):
                """목록 → 항차 → 학습 시드 순으로 묶어 재표집한다."""
                q = np.percentile([D[l[:, None, None], v[..., None], s].mean() for l, v, s in draws], CI)
                m[f"{c}_{g}_{key}"], m[f"{c}_{g}_{key}_ci"] = float(D.mean()), q.tolist()
                return q[0]
            for k, (a, b) in {**MAIN, **REPORT}.items():
                D = C[a] - C[b]; low = put(k, D); by = D.mean((1, 2))
                m[f"{c}_{g}_{k}_lists_better"] = int((by > 0).sum()); m |= {f"{c}_{g}_{k}_{x}": float(y) for x, y in zip(names, by)}
                x, y = A[a], A[b]
                put(f"{k}_lex", np.where(x[..., 0] != y[..., 0], np.sign(x[..., 0] - y[..., 0]), np.sign(x[..., 1] - y[..., 1])))
                if k in MAIN and c != "desc184":
                    m[f"{c}_{g}_{k}_W"] = int(low > 0 and D.mean() >= max(1, .1 * C[a].mean()) and (by > 0).sum() >= np.ceil(.8 * L))
    return m


# ---- 점검 ----
def selftest():
    import p34_lookdiag as L
    from sb3_contrib import MaskablePPO
    import torch
    v, pos, reef, _ = X.fixed("dev", "rand", 184, 2); one = lambda pick, k=0: sail(v[k], pos, reef, pick)
    # 정책: numpy 판이 저장된 모델과 같은 선택을 하고, exp-040 이 남긴 결과를 다시 낸다
    raw = json.loads((MODELS.parent / "raw.json").read_text())
    for c, (order, mc, rule, arm) in CONDS.items():
        vs, *_ = X.fixed("dev", order, mc, 3); p = policy(c, 1); net = MaskablePPO.load(MODELS / f"{c}_ppo_{arm}_s1.zip", device="cpu").policy

        def both(f):
            with torch.no_grad():
                assert (p(f) == net.get_distribution(torch.as_tensor(f.obs("full")), f.lk[0]).mode().numpy()).all()
            return p(f)
        old = next(j for j in raw["raw"] if (j["cond"], j["arm"], j["seed"]) == (c, f"ppo_{arm}", 1))["ckpts"][-1]["runs"]["dev"][:3]
        assert np.allclose(X.sail(vs, pos, reef, both), old), c
        kept = next(x for k, s, x in raw["rules"] if (k, s) == (c, "dev"))[rule][:3]
        assert np.allclose([sail(x, pos, reef, lambda f: f.rule(rule)[0])[:3] for x in vs], kept), c
    # 문턱을 넘는 후보가 없으면 바탕과 같다
    p = policy("rand184", 0); r = lambda f: f.rule("soft"); g = lambda: np.random.default_rng(3); keep = globals()["clear"]
    globals()["clear"] = lambda *_: None
    for b in (r, p):
        e = g(); assert one(lambda f: gate(f, b, "rand", e))[:3] == one(lambda f: b(f)[0])[:3]
    e = g(); assert one(lambda f: switch(f, r, p, "rand", e))[:3] == one(lambda f: r(f)[0])[:3]
    globals()["clear"] = keep
    assert clear(np.array([[1., -1] * 8, [2., 1] * 8]), 2.) == 1 and clear(np.array([[9., -8] * 8]), 2.) is None
    # 균형을 빼고 규칙 soft 를 쓰면 exp-041d 의 gate16 과 같다
    e = g(); x = L.G.load(184, 930000, "rand"); assert np.allclose(x[0], v[0][0])
    assert one(lambda f: gate(f, r, "rand", e, w=0.))[:3] == list(L.sail(*x, 16, 2., g()))
    # 같은 상태에서 이어 붙인 모의가 실제 항해와 같다(표본 대신 실제 순서)
    f = X.Fleet(pos, reef, 1); f.start(0, v[1]); f.see()
    for _ in range(60):
        f.put(p(f)); f.see()
    t = f.t[0]; F = [(f.q[0, t + 1:-1], f.pol[0, t + 1:-1])] * M; y = one(lambda f: p(f)[0], 1)
    assert np.allclose(Sim(f, F, 1).finish(np.full(M, p(f)[0]), p, W), 20 * y[0] + y[1] + W * 184 * y[2])
    # 집계: gate_policy 만 5 싸다
    X_ = lambda c: [[0, c, 0., 0.]]
    raw = [dict(cond=c, name=n, i=i, out=dict(rule=X_(20), gate_rule=X_(15), policy=X_(20) * 2, gate_policy=X_(10) * 2, switch=X_(20) * 2)) for c in CONDS for n in NEW for i in range(3)]
    m = summary(raw, {"new": NEW})
    assert m["rand184_new_learn_W"] == m["rand184_new_solve_W"] == 1 and m["rand184_new_learn"] == 5 and m["rand184_new_switch"] == 0 and "desc184_new_learn_W" not in m
    print("selftest ok")


def main(smoke):
    rd = Path(os.environ["PWW_RESULT_DIR"])
    # 배선 점검은 개발 목록과 개발 시드만 쓴다. 처음 보는 목록은 열지 않는다
    groups, seeds, first, n = ({"seen": SEEN}, range(2), 930000, 2) if smoke else ({"new": NEW, "seen": SEEN}, SEEDS, FIRST, N)
    jobs = [(c, x, i, seeds, first, n) for i in range(n) for c in list(CONDS)[::-1] for g in groups.values() for x in g]
    with get_context("fork").Pool(int(os.environ.get("P35_PROCS", 32))) as p:
        raw = []
        for k, r in enumerate(p.imap_unordered(job, jobs, chunksize=1), 1):
            raw.append(r); print(f"PWW_PROGRESS {k}/{len(jobs)}", flush=True)
    (rd / "raw.json").write_text(json.dumps(raw))
    m = summary(raw, groups); m |= {f"{j['cond']}_dropped_{j['name']}": j["dropped"] for j in raw}
    (rd / "metrics.json").write_text(json.dumps(dict(m, sota_axes_na="학습의 몫과 해결책 후보의 비교. 외부 방법과의 비교가 아니다"), indent=1))


if __name__ == "__main__":
    if "selftest" in sys.argv:
        selftest()
    elif "time" in sys.argv:        # 개발 항차 하나의 팔마다 결정당 시간(비용은 찍지 않는다)
        for c in CONDS:
            r = job((c, "VSLow1", 0, range(1), 930000, 1))["out"]; print(c, {k: round(x[0][3] * CONDS[c][1], 1) for k, x in r.items()})
    else:
        main("--smoke" in sys.argv)

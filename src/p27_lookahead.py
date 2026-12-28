# PWW-DISCLOSURE: exp-028 에서 학습 정책이 규칙 tight 에 진 뒤 만든 해결책 후보의 판별 실험이다. 등록: paper/targets/prereg-exp-029p.md
"""exp-029p: 앞을 내다보는 모의가 찾은 이탈을 정책에 옮긴다.

라벨: 상태마다 베이를 하나씩 놓고 나머지를 기본 정책으로 끝까지 모의한 비용의 tight 대비 감소량.
정책: tight 를 기본으로, 신경망 묶음의 (평균 - κ×표준편차)가 0 보다 큰 베이가 있을 때만 벗어난다.
목록은 새로 실을 화물만 쓴다. 학습 VSLow1·3, 평가 VSLow2.
usage: p27_lookahead.py [--smoke] | dev | selftest   (dev: 학습 항차만으로 EPOCHS 를 고른다)
"""
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p24_headroom as P24  # noqa: E402
from p21_sizetransfer import net_ci  # noqa: E402
from p26_loadonly import load_only  # noqa: E402

P24.load_lls = load_only                       # 이미 실린 화물을 뺀 목록만 쓴다
TRAIN, EVAL = ("VSLow1", "VSLow3"), ("VSLow2",)
EVAL_SEEDS = tuple(range(800, 864))
N1, N2, N_SEEDS, N_NETS, EPOCHS, PROCS = 512, 128, 3, 5, 120, 30     # N1·N2: 화물 수마다 1차·2차 라벨을 만들 항차 수
DEV_EPOCHS = (12, 40, 120)
W_UNPL, SCALE, CLIP = 20.0, 5.0, 4.0           # 라벨 = clip(감소량 / SCALE, ±CLIP)
G, NP = 6 + 2 * (P24.MAX_POD + 2), P24.MAX_POD + 2
F = 11 + 4 * P24.STACKS
LEARNED = {"state": (0, 0.0), "gate_state": (0, 1.0), "remain": (1, 0.0), "gate_remain": (1, 1.0), "iter2": (2, 1.0)}   # 묶음 번호, κ


def voyage(names, mc, s):
    """큐 순서의 화물 배열(POD, TEU, 냉동, 무게), POL, 베이 위치, 냉동 베이."""
    P24.TRAIN_LISTS = names
    e, pool, _, taken = P24.make(mc, s)
    C = e.ll.containers
    return pool[taken], np.array([C[i].pol for i in taken]), e._bay_pos, np.array([b in e.reefer_set for b in range(P24.BAYS)])


def remaining(q, pol):
    """remaining[t] = t 번째 화물을 놓을 때 뒤에 남은 화물의 (같은 POL, 뒤 POL) × 양하항 개수. 순서는 담지 않는다."""
    n, out = len(q), np.zeros((len(q), 2, NP))
    pod = q[:, 0].astype(int)
    for t in range(n):
        same = pol[t + 1:] == pol[t]
        for g, m in enumerate((same, ~same)):
            out[t, g] = np.bincount(pod[t + 1:][m], minlength=NP)
    return out


def feats(S, c, look, rem, frac):
    """베이마다의 입력 F 개와 공통 입력 G 개. rem 은 현재 화물 뒤에 남은 개수."""
    ok, j, blk, k = look
    R, B = ok.shape
    pod = c[:, :1]
    pick = lambda x: np.take_along_axis(x, j[..., None], -1)[..., 0]
    top, h = pick(S.top), pick(S.h)
    lcg = (S.mom[:, :1] + c[:, 3:] * S.pos) / (S.mom[:, 1:] + c[:, 3:])
    tight = np.eye(B)[k.argmin(-1)]
    cum = np.cumsum(rem.sum(0))                                      # cum[p] = 양하항이 p 이하인 남은 화물 수
    o = np.argsort(-S.top, -1, kind="stable")                        # 열 번호가 아니라 맨 위 양하항 순으로 늘어놓는다
    st, sh = np.take_along_axis(S.top, o, -1), np.take_along_axis(S.h, o, -1)
    n = max(cum[-1], 1)
    x = [ok, np.minimum(blk, 10) / 10, (top - pod) / 13, top == 0, h / P24.TIERS, lcg, np.abs(lcg), S.h.mean(-1) / P24.TIERS,
         np.broadcast_to(S.reef_ok, (R, B)), tight, cum[top] / n]
    x = np.concatenate([np.stack(x, -1), st / 13, sh / P24.TIERS, cum[st] / n, (S.less[:, :, :, -1] > 0)], -1)
    g = np.concatenate([pod / 13, c[:, 1:2] - 1, c[:, 2:3], c[:, 3:] / 30, np.full((R, 1), frac),
                        np.broadcast_to(cum[pod[:, 0].astype(int)][:, None] / n, (R, 1)), np.broadcast_to(rem.ravel() / 50, (R, 2 * NP))], -1)
    return x.astype(np.float32), g.astype(np.float32)


def hide(x, g):
    """남은 화물 정보를 지운다(state 판)."""
    x, g = x.copy(), g.copy()
    x[..., 10] = 0; x[..., 11 + 2 * P24.STACKS:11 + 3 * P24.STACKS] = 0; g[..., 5:] = 0
    return x, g


class Net(torch.nn.Module):
    """신경망 N_NETS 개를 한꺼번에. 베이마다 같은 함수를 쓰고 평균으로 다른 베이를 본다."""

    def __init__(self, d=64):
        super().__init__()
        mk = lambda i, o: torch.nn.Parameter(torch.randn(N_NETS, i, o) * (2 / i) ** .5)
        self.w = torch.nn.ParameterList([mk(F + G, d), mk(d, d), mk(2 * d, d), mk(d, 1)])
        self.b = torch.nn.ParameterList([torch.nn.Parameter(torch.zeros(N_NETS, 1, o)) for o in (d, d, d, 1)])

    def forward(self, x, g):
        """x: R×B×F, g: R×G → N_NETS×R×B (tight 대비 감소량)."""
        R, B, _ = x.shape
        lin = lambda i, z: torch.baddbmm(self.b[i], z, self.w[i])
        z = torch.cat([x, g[:, None].expand(-1, B, -1)], -1).reshape(1, R * B, -1).expand(N_NETS, -1, -1)
        z = torch.relu(lin(1, torch.relu(lin(0, z)))).view(N_NETS, R, B, -1)
        z = torch.cat([z, z.mean(2, keepdim=True).expand_as(z)], -1).reshape(N_NETS, R * B, -1)
        y = lin(3, torch.relu(lin(2, z))).view(N_NETS, R, B)
        t = x[None, ..., 9]                                          # tight 가 고른 베이
        return y - (y * t).sum(-1, keepdim=True)


@torch.no_grad()
def act(S, c, rem, frac, pol):
    """pol = (net, κ, 남은 화물을 보는가). None 이면 tight."""
    look = S.look(c)
    a = look[3].argmin(-1)
    if pol is None:
        return a
    net, kappa, see = pol
    x, g = feats(S, c, look, rem, frac)
    if not see:
        x, g = hide(x, g)
    y = net(torch.from_numpy(x), torch.from_numpy(g))
    s = (y.mean(0) - kappa * y.std(0)).numpy()
    s = np.where(look[0], s, -np.inf)
    b = s.argmax(-1)
    return np.where(s[np.arange(len(a)), b] > 1e-6, b, a)


def lookahead(S, q, rem, t, pol):
    """베이마다 q[t] 를 놓고 나머지를 pol 로 끝까지 모의한 비용(불가능한 베이는 inf)."""
    ok = S.look(q[t][None])[0][0]
    cand = np.flatnonzero(ok)
    sim = S.repeat(len(cand))
    sim.step(np.repeat(q[t][None], len(cand), 0), cand)
    for i in range(t + 1, len(q)):
        c = np.repeat(q[i][None], len(cand), 0)
        sim.step(c, None if pol is None else act(sim, c, rem[i], 1 - i / len(q), pol))
    out = np.full((2, len(ok)), np.inf)
    out[0, cand], out[1, cand] = sim.unpl, sim.over
    return out


def sail(names, mc, s, pol, search=False, follow="search", record=False):
    """항해 한 번. search 면 매 결정에 lookahead 를 돌린다. follow: 실제로 두는 수(search 의 최선 | pol)."""
    q, port, pos, reef = voyage(names, mc, s)
    rem = remaining(q, port)
    S = P24.Batch(pos, reef)
    X, sec, n, dev = [], 0.0, len(q), 0
    for t in range(n):
        c, t0 = q[t][None], time.perf_counter()
        look = S.look(c)
        a = act(S, c, rem[t], 1 - t / n, pol)
        if search and look[0].sum() > 1:
            u, o = lookahead(S, q, rem, t, pol)
            if record:
                cost = W_UNPL * u + o
                y = np.where(look[0][0], cost[look[3].argmin()] - np.where(look[0][0], cost, 0), 0)
                X.append((*(z[0] for z in feats(S, c, look, rem[t], 1 - t / n)), y.astype(np.float32)))
            if follow == "search":
                best = min(np.flatnonzero(look[0][0]), key=lambda b: (u[b], o[b], b != a[0]))
                a = np.array([best])
        sec += time.perf_counter() - t0
        dev += int(look[0].any() and a[0] != look[3].argmin())
        S.step(c, a)
    r = dict(overstow=int(S.over[0]), unplaced=int(S.unpl[0]), lcg=float(abs(S.mom[0, 0] / S.mom[0, 1])), deviations=dev, ms=1000 * sec / n)
    return (r, [np.stack(z) for z in zip(*X)]) if record else r


def load_pol(p):
    if p is None:
        return None
    path, kappa, see = p
    net = Net(); net.load_state_dict(torch.load(path)); net.eval()
    return net, kappa, see


def job(a):
    torch.set_num_threads(1)
    names, mc, s, p, kw = a
    return sail(names, mc, s, load_pol(p), **kw)


def fit(D, see, seed, epochs):
    """신경망마다 다른 부분표본(63%)으로 배운다."""
    torch.manual_seed(seed)
    x, g, y = D
    if not see:
        x, g = hide(x, g)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    x, g, y = (torch.from_numpy(z).to(dev) for z in (x, g, y))
    y = (y / SCALE).clamp(-CLIP, CLIP); ok = x[..., 0]
    net = Net().to(dev); keep = (torch.rand(N_NETS, len(x), device=dev) < 0.63).float()
    steps = epochs * (len(x) // 2048 + 1)
    opt = torch.optim.Adam(net.parameters(), 1e-3); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    for _ in range(steps):
        i = torch.randint(0, len(x), (2048,), device=dev)
        l = torch.nn.functional.smooth_l1_loss(net(x[i], g[i]), y[i].expand(N_NETS, -1, -1), reduction="none") * ok[i]
        l = (l.sum(-1) / ok[i].sum(-1) * keep[:, i]).mean()
        opt.zero_grad(); l.backward(); opt.step(); sch.step()
    return net.cpu(), float(l.detach())


def labels(pool, loads, n, seed0, pol):
    """학습 항차에서 만든 라벨. 항차의 절반은 탐색의 최선을, 절반은 pol 의 수를 따라가며 상태를 모은다."""
    jobs = [(TRAIN, mc, seed0 + 10000 * i + s, pol, dict(search=True, record=True, follow=("search", "pol")[s // 2 % 2]))
            for i, mc in enumerate(loads) for s in range(n)]
    return [np.concatenate(z) for z in zip(*(d for _, d in pool.map(job, jobs, chunksize=1)))]


def dev():
    """EPOCHS 후보마다 두 신경망을 배워 학습 항차의 처음 쓰는 시드에서 비용(20 × 미적재 + overstow)을 잰다."""
    out = Path(os.environ["PWW_RESULT_DIR"]); M = {}
    with get_context("spawn").Pool(PROCS) as pool:
        D = labels(pool, P24.LOADS, N1, 2000, None)
        pols = {"tight": None}
        for ep in DEV_EPOCHS:
            for m in (0, 1):
                net, M[f"loss_ep{ep}_net{m}"] = fit(D, bool(m), 900 + m, ep)
                f = str(out / f"dev{ep}_{m}.pt"); torch.save(net.state_dict(), f)
                pols |= {f"ep{ep}_net{m}_k{k}": (f, float(k), bool(m)) for k in (0, 1)}
        keys = [(n, mc, s) for n in pols for mc in P24.LOADS for s in range(900000, 900064)]
        res = pool.map(job, [(TRAIN, mc, s, pols[n], {}) for n, mc, s in keys], chunksize=4)
    for n in pols:
        M[f"cost_{n}"] = float(np.mean([W_UNPL * r["unplaced"] + r["overstow"] for k, r in zip(keys, res) if k[0] == n]))
    # 고르는 규칙(등록): 네 정책의 평균 비용이 가장 작은 학습 횟수
    tot = {ep: float(np.mean([M[f"cost_ep{ep}_net{m}_k{k}"] for m in (0, 1) for k in (0, 1)])) for ep in DEV_EPOCHS}
    M |= dict(mean_cost={str(k): v for k, v in tot.items()}, chosen=min(tot, key=tot.get), sota_axes_na="학습 횟수 조정, 학습 항차만 사용")
    (out / "metrics.json").write_text(json.dumps(M, indent=1))


def compare(A, T):
    """A: 학습 시드×항차 결과, T: 상대의 결과(학습 시드가 하나면 모두와, 여럿이면 같은 시드끼리 견준다)."""
    u, o = (np.array([[r[k] for r in x] for x in A], float) for k in ("unplaced", "overstow"))
    tu, to = (np.array([[r[k] for r in x] for x in T], float) for k in ("unplaced", "overstow"))
    c = net_ci(np.where(u != tu, np.sign(tu - u), np.sign(to - o)))
    return dict(net=c["net"], net_ci95=c["ci95"], overstow_cut=float(1 - o.mean() / to.mean()) if to.mean() else 0.0, unplaced_diff=float((u - tu).mean()))


def main(smoke):
    out = Path(os.environ["PWW_RESULT_DIR"]); loads = P24.LOADS[:1] if smoke else P24.LOADS
    n1, n2, ns, ep, seeds = (8, 4, 1, 1, EVAL_SMOKE) if smoke else (N1, N2, N_SEEDS, EPOCHS, EVAL_SEEDS)
    ctx = get_context("spawn")
    with ctx.Pool(PROCS) as pool:
        D1 = labels(pool, loads, n1, 2000, None)
        pols, loss = {n: [] for n in LEARNED}, {}
        for k in range(ns):
            paths = []
            for m in (0, 1):
                net, loss[f"net{m}_s{k}"] = fit(D1, bool(m), 100 * k + m, ep)
                paths.append(str(out / f"net{m}_s{k}.pt")); torch.save(net.state_dict(), paths[-1])
            base = (paths[1], 1.0, True)
            D2 = labels(pool, loads, n2, 100000 * (k + 1), base)
            net, loss[f"net2_s{k}"] = fit(D2, True, 100 * k + 2, ep * (len(D1[0]) // len(D2[0]) + 1))
            paths.append(str(out / f"net2_s{k}.pt")); torch.save(net.state_dict(), paths[-1])
            for n, (m, kappa) in LEARNED.items():
                pols[n].append((paths[m], kappa, m > 0))
        runs = {"tight": [(None, {})], "roll_tight": [(None, dict(search=True))], "roll_pi": [(p, dict(search=True)) for p in pols["gate_remain"]],
                **{n: [(p, {}) for p in ps] for n, ps in pols.items()}}
        keys = [(n, k, mc, s) for n, v in runs.items() for k in range(len(v)) for mc in loads for s in seeds]
        res = dict(zip(keys, pool.map(job, [(EVAL, mc, s, *runs[n][k]) for n, k, mc, s in keys], chunksize=1)))
    M, pts = {}, {}
    for mc in loads:
        R = {n: [[res[n, k, mc, s] for s in seeds] for k in range(len(v))] for n, v in runs.items()}
        for n, A in R.items():
            pts[f"{n}|{mc}"] = {k: float(np.mean([[r[k] for r in x] for x in A])) for k in A[0][0]}
            for ref in ("tight", "roll_tight", "gate_remain"):
                # 학습한 상대(gate_remain)는 반복 후보와만 견준다
                if n not in (ref, "tight") and (ref != "gate_remain" or n in ("iter2", "roll_pi")):
                    M |= {f"P_{n}_mc{mc}_vs_{ref}_{k}": v for k, v in compare(A, R[ref]).items()}
    M |= dict(points=pts, loss=loss, n_samples=len(D1[0]), sota_axes_na="해결책 후보의 판별 실험")
    (out / "metrics.json").write_text(json.dumps(M, indent=1))
    (out / "raw.json").write_text(json.dumps([[*k, v] for k, v in res.items()]))


EVAL_SMOKE = (0, 1)                            # 배선 점검은 평가 시드를 쓰지 않는다


def selftest():
    assert not set(TRAIN) & set(EVAL) and min(EVAL_SEEDS) > 763 and max(EVAL_SEEDS) < 2000
    q, port, pos, reef = voyage(EVAL, 144, 0)
    rem = remaining(q, port)
    assert rem[0].sum() == 143 and rem[-1].sum() == 0 and rem[3].sum(0)[int(q[4, 0])] >= 1
    # tight 와 rollout(tight) 이 exp-026 의 구현과 같은 값인가
    P24.TRAIN_LISTS = EVAL
    e, pool, grp, taken = P24.make(144, 0)
    for mode, kw in (("tight", {}), ("known", dict(search=True))):
        r = sail(EVAL, 144, 0, None, **kw); o = P24.run(pool, grp, taken, e._bay_pos, reef, mode, 0, 0)
        assert (r["overstow"], r["unplaced"]) == o[:2], (mode, r, o)
    # 라벨: tight 의 수는 0, 신경망도 tight 의 수에 0 을 준다. 남은 화물을 가리면 남은 화물을 바꿔도 출력이 같다
    _, (x, g, y) = sail(TRAIN, 144, 1, None, search=True, record=True)
    assert (y[x[..., 9] == 1] == 0).all() and x.shape[1:] == (8, F) and g.shape[1] == G and np.isfinite(y).all()
    torch.manual_seed(0); net = Net(); p = net(torch.from_numpy(x), torch.from_numpy(g))
    assert float(p.detach()[:, torch.from_numpy(x[..., 9] == 1)].abs().max()) == 0
    S = P24.Batch(pos, reef)
    for i in range(60):
        S.step(q[i][None])
    c, L = q[60][None], S.look(q[60][None])
    f = [feats(S, c, L, r, .5) for r in (rem[60], rem[10])]
    assert any((u != v).any() for u, v in zip(*f)) and all((u == v).all() for u, v in zip(hide(*f[0]), hide(*f[1])))
    # κ 가 아주 크면 어느 상태에서도 tight 와 같다
    a, b = sail(EVAL, 144, 1, (net, 1e6, True)), sail(EVAL, 144, 1, None)
    assert a["overstow"] == b["overstow"] and a["deviations"] == 0
    # 비교 부호: 미적재가 먼저, 그다음 overstow
    z = lambda u, o: dict(unplaced=u, overstow=o)
    assert compare([[z(0, 9)]], [[z(1, 0)]])["net"] == 1 and compare([[z(0, 9)]], [[z(0, 5)]])["net"] == -1
    print("selftest ok")


if __name__ == "__main__":
    selftest() if "selftest" in sys.argv else dev() if "dev" in sys.argv else main("--smoke" in sys.argv)

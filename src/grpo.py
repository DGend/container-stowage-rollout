# PWW-DISCLOSURE: public
"""GRPO (Group Relative Policy Optimization) for the container stowage env.

Critic-free online RL: for each group we roll out G stochastic episodes from the
SAME instance, normalize their returns within the group to form advantages, and
update the masked-categorical policy with a PPO-style clipped surrogate. This is
the second online-RL method (besides PPO) for the paper-B comparison.

The trained Policy exposes `predict(obs, action_masks, deterministic)` so it plugs
straight into baselines.evaluate() like an sb3 model.
"""
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn

from stowage_benchmark import parse_loadlist, BENCH, Vessel
from stowage_env import ContainerStowageEnv, RewardWeights
from policy_gat import DenseGATv2

VESSEL = Vessel("VS_r", bays=8, stacks=4, tiers=10, tcg_tol=0.1, hydro=[])
MC = 200
LOADLISTS = [parse_loadlist(BENCH / "container_instances" / "Vessel_S" / f"VSLow{i}.txt")
             for i in (1, 2, 3)]
NEG = -1e9


class MlpPolicy(nn.Module):
    def __init__(self, obs_dim, n_bays, hidden=128):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(),
                                  nn.Linear(hidden, hidden), nn.Tanh())
        self.head = nn.Linear(hidden, n_bays)

    def logits(self, obs):
        return self.head(self.body(obs))

    def predict(self, obs, action_masks, deterministic=True):
        with torch.no_grad():
            lg = self.logits(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))[0].numpy()
        lg = np.where(action_masks, lg, NEG)
        a = int(lg.argmax()) if deterministic else int(
            np.random.default_rng().choice(len(lg), p=_softmax(lg)))
        return a, None


class GatPolicy(nn.Module):
    """Same dense-GATv2 encoder as PPO's GAT extractor, with a bay-logit head."""
    def __init__(self, n_bays, bay_feat=5, cont_feat=6, hid=16, heads=4, layers=2):
        super().__init__()
        self.n, self.bf, self.cf = n_bays, bay_feat, cont_feat
        d = hid * heads
        self.in_proj = nn.Linear(bay_feat + cont_feat, d)
        self.gats = nn.ModuleList([DenseGATv2(d, hid, heads) for _ in range(layers)])
        self.node_head = nn.Sequential(nn.Linear(d + cont_feat, 64), nn.Tanh(), nn.Linear(64, 1))

    def logits(self, obs):
        b = obs.shape[0]
        cont = obs[:, :self.cf]
        bays = obs[:, self.cf:].reshape(b, self.n, self.bf)
        h = torch.relu(self.in_proj(torch.cat(
            [bays, cont.unsqueeze(1).expand(-1, self.n, -1)], -1)))
        for g in self.gats:
            h = torch.relu(g(h)) + h
        node = torch.cat([h, cont.unsqueeze(1).expand(-1, self.n, -1)], -1)
        return self.node_head(node).squeeze(-1)          # per-bay logit [B, n_bays]

    predict = MlpPolicy.predict


def _softmax(x):
    e = np.exp(x - x.max()); return e / e.sum()


def make_env(stability, seed):
    return ContainerStowageEnv(VESSEL, LOADLISTS, max_containers=MC,
                               reward_weights=RewardWeights(stability=stability),
                               rotation="random", seed=seed)


def _collect(env, policy, seed):
    """One stochastic episode; returns (transitions, return). transitions hold
    (obs, action, mask, logp_old)."""
    obs, _ = env.reset(seed=seed)
    tr, R = [], 0.0
    while True:
        m = env.action_masks()
        if not m.any():
            a = 0; obs, r, term, trunc, _ = env.step(a); R += r
            if term or trunc: break
            continue
        with torch.no_grad():
            lg = policy.logits(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))[0]
        lg = torch.where(torch.as_tensor(m), lg, torch.tensor(NEG))
        dist = torch.distributions.Categorical(logits=lg)
        a = int(dist.sample())
        tr.append((obs.copy(), a, m.copy(), float(dist.log_prob(torch.tensor(a)))))
        obs, r, term, trunc, _ = env.step(a); R += r
        if term or trunc: break
    return tr, R


def train_grpo(backbone, stability, seed, iters=8, groups=5, G=6, epochs=4,
               clip=0.2, lr=3e-4, ent=0.01):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    probe = make_env(stability, seed); o, _ = probe.reset(seed=seed)
    obs_dim, n_bays = o.shape[0], probe.max_bays
    policy = (GatPolicy(n_bays) if backbone == "gat" else MlpPolicy(obs_dim, n_bays))
    opt = torch.optim.Adam(policy.parameters(), lr=lr)

    for it in range(iters):
        O, A, M, LP, ADV = [], [], [], [], []
        for _ in range(groups):
            env = make_env(stability, int(rng.integers(1 << 30)))
            inst_seed = int(rng.integers(1 << 30))
            eps = [_collect(env, policy, inst_seed) for _ in range(G)]
            Rs = np.array([R for _, R in eps], np.float32)
            adv = (Rs - Rs.mean()) / (Rs.std() + 1e-6)
            for (tr, _), a in zip(eps, adv):
                for (obs, act, mask, lp) in tr:
                    O.append(obs); A.append(act); M.append(mask); LP.append(lp); ADV.append(a)
        if not O:
            continue
        O = torch.as_tensor(np.array(O), dtype=torch.float32)
        A = torch.as_tensor(A); M = torch.as_tensor(np.array(M))
        LP = torch.as_tensor(LP, dtype=torch.float32)
        ADV = torch.as_tensor(ADV, dtype=torch.float32)
        idx = np.arange(len(A))
        for _ in range(epochs):
            rng.shuffle(idx)
            for s in range(0, len(idx), 512):
                b = idx[s:s + 512]
                lg = policy.logits(O[b])
                lg = torch.where(M[b], lg, torch.full_like(lg, NEG))
                dist = torch.distributions.Categorical(logits=lg)
                logp = dist.log_prob(A[b])
                ratio = torch.exp(logp - LP[b])
                a = ADV[b]
                loss = -torch.min(ratio * a, torch.clamp(ratio, 1 - clip, 1 + clip) * a).mean()
                loss = loss - ent * dist.entropy().mean()
                opt.zero_grad(); loss.backward(); opt.step()
    return policy


if __name__ == "__main__":
    import sys
    from baselines import evaluate, POLICIES
    from sb3_contrib.common.wrappers import ActionMasker
    stab = float(sys.argv[1]) if len(sys.argv) > 1 else 2.0
    bk = sys.argv[2] if len(sys.argv) > 2 else "mlp"
    mk = lambda s: ActionMasker(make_env(stab, s), lambda e: e.action_masks())
    pod = evaluate(mk, act_fn=POLICIES["podbin"])
    pol = train_grpo(bk, stab, seed=0)
    gr = evaluate(mk, model=pol)
    print(f"[stab={stab} {bk}] podbin return={pod['return'][0]:+.3f} | "
          f"GRPO return={gr['return'][0]:+.3f} overstow={gr['overstow'][0]:.0f} "
          f"util={gr['utilization'][0]:.2f} |lcg|={gr['lcg'][0]:.3f}")

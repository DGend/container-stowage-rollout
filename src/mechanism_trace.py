# PWW-DISCLOSURE: public
"""Traced GRPO training for goal.md C3 (mechanism diagnosis): does GRPO's own
pre-normalization within-group return variance explain why it loses to podbin?

topic B's grpo.train_grpo() is not modified (Iron Law: public code reuse
without touching the original) -- its training loop has no callback hook, so
this duplicates the loop body with one extra line (recording `Rs` per group
before normalization) rather than patching the original module. Everything
else (policy classes, make_env, collection) is imported and reused as-is.
"""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
import torch

TOPIC_B_SRC = Path(__file__).resolve().parent
if str(TOPIC_B_SRC) not in sys.path:
    sys.path.insert(0, str(TOPIC_B_SRC))

from grpo import make_env, GatPolicy, MlpPolicy, _collect, NEG  # noqa: E402
import grpo as _grpo_module  # noqa: E402
from stowage_env import ContainerStowageEnv, RewardWeights  # noqa: E402


def train_grpo_traced(backbone, stability, seed, iters=8, groups=5, G=6,
                       epochs=4, clip=0.2, lr=3e-4, ent=0.01):
    """Same algorithm as grpo.train_grpo, plus group_returns_per_iter: for
    each training iteration, the list of raw (pre-normalization) return
    arrays -- one per group -- that produced that iteration's advantages."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    probe = make_env(stability, seed)
    o, _ = probe.reset(seed=seed)
    obs_dim, n_bays = o.shape[0], probe.max_bays
    policy = (GatPolicy(n_bays) if backbone == "gat" else MlpPolicy(obs_dim, n_bays))
    opt = torch.optim.Adam(policy.parameters(), lr=lr)

    group_returns_per_iter = []

    for it in range(iters):
        O, A, M, LP, ADV = [], [], [], [], []
        iter_group_returns = []
        for _ in range(groups):
            env = make_env(stability, int(rng.integers(1 << 30)))
            inst_seed = int(rng.integers(1 << 30))
            eps = [_collect(env, policy, inst_seed) for _ in range(G)]
            Rs = np.array([R for _, R in eps], np.float32)
            iter_group_returns.append(Rs.tolist())
            adv = (Rs - Rs.mean()) / (Rs.std() + 1e-6)
            for (tr, _), a in zip(eps, adv):
                for (obs, act, mask, lp) in tr:
                    O.append(obs); A.append(act); M.append(mask); LP.append(lp); ADV.append(a)
        group_returns_per_iter.append(iter_group_returns)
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
    return policy, group_returns_per_iter


def train_grpo_traced_reefer_aware(backbone, stability, seed, reefer_bays,
                                    iters=8, groups=5, G=6, epochs=4,
                                    clip=0.2, lr=3e-4, ent=0.01):
    """Same as train_grpo_traced, but builds the env directly with an
    explicit reefer_bays instead of going through grpo.make_env (which does
    not accept reefer_bays and silently ignores it -- see exp-004's
    known_limitation_reefer_axis, 2026-09-16). Reads VESSEL/MC/LOADLISTS from
    the grpo module's globals, same convention run_config()/run_config_traced()
    already use to configure a sweep point."""
    def make_env_reefer_aware(seed_):
        return ContainerStowageEnv(
            _grpo_module.VESSEL, _grpo_module.LOADLISTS,
            max_containers=_grpo_module.MC,
            reward_weights=RewardWeights(stability=stability),
            rotation="random", seed=seed_, reefer_bays=reefer_bays,
        )

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    probe = make_env_reefer_aware(seed)
    o, _ = probe.reset(seed=seed)
    obs_dim, n_bays = o.shape[0], probe.max_bays
    policy = (GatPolicy(n_bays) if backbone == "gat" else MlpPolicy(obs_dim, n_bays))
    opt = torch.optim.Adam(policy.parameters(), lr=lr)

    group_returns_per_iter = []

    for it in range(iters):
        O, A, M, LP, ADV = [], [], [], [], []
        iter_group_returns = []
        for _ in range(groups):
            env = make_env_reefer_aware(int(rng.integers(1 << 30)))
            inst_seed = int(rng.integers(1 << 30))
            eps = [_collect(env, policy, inst_seed) for _ in range(G)]
            Rs = np.array([R for _, R in eps], np.float32)
            iter_group_returns.append(Rs.tolist())
            adv = (Rs - Rs.mean()) / (Rs.std() + 1e-6)
            for (tr, _), a in zip(eps, adv):
                for (obs, act, mask, lp) in tr:
                    O.append(obs); A.append(act); M.append(mask); LP.append(lp); ADV.append(a)
        group_returns_per_iter.append(iter_group_returns)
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
    return policy, group_returns_per_iter

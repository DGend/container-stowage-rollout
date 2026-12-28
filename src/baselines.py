# PWW-DISCLOSURE: public
"""Non-learned baselines and a common rollout/eval harness for paper B.

Policies (all respect the action mask):
  - random   : uniform over valid bays
  - podbin   : bay = POD mod n_bays (group same-POD together)
  - greedy   : choose the valid bay minimizing the immediate overstow (blocking),
               tie-broken by most remaining capacity — a strong myopic heuristic.

`evaluate()` returns mean ± std of overstow, utilization, and episode return
(the sum of shaped rewards) over `n` episodes with fixed seeds, so learned and
non-learned policies are compared on identical instances.
"""
from __future__ import annotations
import numpy as np


def _teu(env, c):
    return 2 if env.ll.types[c.type_id].length == 40 else 1


def act_random(env, mask, rng):
    return int(rng.choice(np.flatnonzero(mask)))


def act_podbin(env, mask, rng):
    c = env._cur()
    a = int(c.pod) % env.max_bays
    return a if mask[a] else int(np.flatnonzero(mask)[0])


def act_greedy(env, mask, rng):
    c = env._cur(); teu = _teu(env, c)
    best, best_key = None, None
    for b in np.flatnonzero(mask):
        blk = env.bays[b].peek_blocking(c.pod, teu)
        if blk is None:
            continue
        rem = env.bays[b].cap() - env.bays[b].teu_used()
        key = (-blk, rem)                       # min blocking, then most room
        if best_key is None or key > best_key:
            best_key, best = key, int(b)
    return best if best is not None else int(np.flatnonzero(mask)[0])


POLICIES = {"random": act_random, "podbin": act_podbin, "greedy": act_greedy}


def rollout(env, act_fn=None, model=None, seed=0):
    """One episode; returns (overstow, utilization, episode_return, |lcg|)."""
    from sb3_contrib.common.maskable.utils import get_action_masks
    obs, info = env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    R = 0.0
    while True:
        m = env.action_masks()
        if not m.any():
            a = 0
        elif model is not None:
            a, _ = model.predict(obs, action_masks=get_action_masks(env),
                                 deterministic=True)
            a = int(a)
        else:
            a = act_fn(env.unwrapped, m, rng)
        obs, r, term, trunc, info = env.step(a)
        R += r
        if term or trunc:
            break
    return info["overstow"], info["utilization"], R, abs(info.get("lcg", 0.0))


def evaluate(make_env, act_fn=None, model=None, seeds=(0, 1, 2, 3, 4)):
    ov, ut, rr, lc = [], [], [], []
    for s in seeds:
        env = make_env(s)
        o, u, R, l = rollout(env, act_fn=act_fn, model=model, seed=1000 + s)
        ov.append(o); ut.append(u); rr.append(R); lc.append(l)
    m = lambda x: (float(np.mean(x)), float(np.std(x)))
    return {"overstow": m(ov), "utilization": m(ut), "return": m(rr), "lcg": m(lc)}

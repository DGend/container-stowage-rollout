# PWW-DISCLOSURE: public
"""Container stowage environment (v1: master bay planning) over the public
Larsen & Pacino (2020) benchmark. Released with paper B.

Design: docs/env_design.md. The agent chooses a BAY for each container (in POL
order); a deterministic rule places it within the bay; re-handling (overstow) is
computed on the real column stacks; a longitudinal-center-of-gravity (LCG) proxy
scores stability. The interface mirrors a Gymnasium env with `action_masks()`,
so sb3-contrib MaskablePPO / the modular RL trainers plug in unchanged.

Dependencies: numpy, gymnasium (standard). No project-internal imports beyond the
benchmark parser.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except Exception:                      # allow import without gymnasium for parsing
    gym = None

from stowage_benchmark import LoadList, Vessel, TransportType


@dataclass
class RewardWeights:
    util: float = 1.0
    overstow: float = 1.0
    stability: float = 0.3
    fail_penalty: float = 1.0          # subtracted per un-placed container (normalized)


class _Bay:
    """A bay = `stacks` LIFO columns of TEU-height `tiers`."""
    __slots__ = ("stacks", "tiers", "cols", "pos")

    def __init__(self, stacks: int, tiers: int, pos: float):
        self.stacks, self.tiers, self.pos = stacks, tiers, pos
        self.cols: List[List[tuple]] = [[] for _ in range(stacks)]   # (pod, teu, wt)

    def col_height(self, j: int) -> int:
        return sum(t for _, t, _ in self.cols[j])

    def teu_used(self) -> int:
        return sum(self.col_height(j) for j in range(self.stacks))

    def cap(self) -> int:
        return self.stacks * self.tiers

    def can_fit(self, teu: int) -> bool:
        return any(self.col_height(j) + teu <= self.tiers for j in range(self.stacks))

    def _choose_col(self, pod: int, teu: int):
        """Deterministic column choice: minimize new overstow, then pack tight."""
        best, best_key = None, None
        for j in range(self.stacks):
            h = self.col_height(j)
            if h + teu > self.tiers:
                continue
            top_pod = self.cols[j][-1][0] if self.cols[j] else None
            no_overstow = (top_pod is None) or (top_pod >= pod)
            empty = (h == 0)
            key = (1 if no_overstow else 0, 0 if empty else 1, h, top_pod or -1)
            if best_key is None or key > best_key:
                best_key, best = key, j
        return best

    def _blocking(self, j: int, pod: int) -> int:
        return sum(1 for (pd, _, _) in self.cols[j] if pd < pod)

    def peek_blocking(self, pod: int, teu: int):
        """Blocking that placing (pod,teu) would incur, without mutating. None if full."""
        j = self._choose_col(pod, teu)
        return None if j is None else self._blocking(j, pod)

    def place(self, pod: int, teu: int, wt: float) -> int:
        """Place (pod,teu,wt); return the *immediate blocking* it causes (existing
        containers in the chosen column with an earlier POD). Summed over an episode
        this equals the total discharge-simulation overstow."""
        j = self._choose_col(pod, teu)
        blocking = self._blocking(j, pod)
        self.cols[j].append((pod, teu, wt))
        return blocking

    def overstow(self) -> int:
        """Total blocking count over all columns via discharge simulation."""
        tot = 0
        for col in self.cols:
            stack = list(col)                       # bottom -> top (load order)
            ports = sorted({pod for pod, _, _ in stack})
            for p in ports:
                keep = []
                for i, (pod, teu, wt) in enumerate(stack):
                    if pod == p:
                        tot += sum(1 for (pd2, _, _) in stack[i + 1:] if pd2 > p)
                    else:
                        keep.append((pod, teu, wt))
                stack = keep
        return tot

    def mean_pod(self) -> float:
        pods = [pod for col in self.cols for (pod, _, _) in col]
        return float(np.mean(pods)) if pods else 0.0

    def has_earlier_pod(self, pod: int) -> bool:
        return any(pd < pod for col in self.cols for (pd, _, _) in col)


def _teu(t: TransportType) -> int:
    return 2 if t.length == 40 else 1


class ContainerStowageEnv(gym.Env if gym else object):
    """Master bay-planning MDP over benchmark instances."""
    metadata = {"render_modes": []}

    def __init__(self, vessel: Vessel, loadlists: Sequence[LoadList],
                 max_containers: Optional[int] = None, max_bays: Optional[int] = None,
                 reward_weights: RewardWeights = RewardWeights(),
                 rotation: str = "round_robin", seed: int = 0,
                 reefer_bays: Optional[int] = None):
        self.vessel = vessel
        self.loadlists = list(loadlists)
        self.max_containers = max_containers
        self.max_bays = max_bays or vessel.bays
        self.rw = reward_weights
        self.rotation = rotation
        self._rng = np.random.default_rng(seed)
        self._ll_idx = 0
        # bay longitudinal positions in [-1, 1] (bow..stern)
        self._bay_pos = np.linspace(-1.0, 1.0, vessel.bays)
        # reefer-capable bays: a scarce subset (default ~25%); reefer cargo is
        # restricted to them — a constraint POD-grouping heuristics ignore.
        n_reef = reefer_bays if reefer_bays is not None else max(1, round(0.25 * vessel.bays))
        self.reefer_set = frozenset(range(n_reef))
        if gym:
            self.action_space = spaces.Discrete(self.max_bays)
            obs_dim = 6 + 5 * self.max_bays
            self.observation_space = spaces.Box(-5.0, 5.0, (obs_dim,), np.float32)
        self._reset_state()

    def _is_reefer(self, c) -> bool:
        return self.ll.types[c.type_id].kind in ("RC", "HR")

    # ---- episode setup ----
    def _pick_loadlist(self) -> LoadList:
        if self.rotation == "round_robin":
            ll = self.loadlists[self._ll_idx % len(self.loadlists)]
            self._ll_idx += 1
        else:
            ll = self.loadlists[int(self._rng.integers(len(self.loadlists)))]
        return ll

    def _reset_state(self):
        self.ll = self._pick_loadlist()
        conts = self.ll.containers
        if self.max_containers is not None and self.max_containers < len(conts):
            # random subsample PRESERVES the POL/POD diversity that forces overstow
            # (taking the first-k would give a homogeneous, trivially-sortable subset)
            idx = self._rng.choice(len(conts), self.max_containers, replace=False)
            conts = [conts[i] for i in idx]
        self.queue = sorted(conts, key=lambda c: (c.pol, c.pod))   # load in POL order
        self.target = len(self.queue)
        self.P = max(self.ll.n_ports, 1)
        self.maxW = max((t.weight for t in self.ll.types.values()), default=40.0)
        self.bays = [_Bay(self.vessel.stacks, self.vessel.tiers, float(p))
                     for p in self._bay_pos]
        self.ptr = 0
        self.placed = 0

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._reset_state()
        return self._obs(), self._info(done=False)

    # ---- observation & mask ----
    def _cur(self):
        return self.queue[self.ptr] if self.ptr < len(self.queue) else None

    def _cur_feats(self):
        c = self._cur()
        if c is None:
            return np.zeros(6, np.float32)
        t = self.ll.types[c.type_id]
        return np.array([c.pol / self.P, c.pod / self.P, (c.pod - c.pol) / self.P,
                         _teu(t) / 2.0, t.weight / self.maxW,
                         1.0 if t.kind in ("RC", "HR") else 0.0], np.float32)

    def _obs(self):
        c = self._cur()
        feats = [self._cur_feats()]
        pod = c.pod if c is not None else 0
        for b in range(self.max_bays):
            if b < self.vessel.bays:
                bay = self.bays[b]
                feats.append(np.array([
                    1.0 - bay.teu_used() / bay.cap(),
                    bay.teu_used() / bay.cap(),
                    bay.mean_pod() / self.P,
                    1.0 if bay.has_earlier_pod(pod) else 0.0,
                    1.0 if b in self.reefer_set else 0.0], np.float32))
            else:
                feats.append(np.zeros(5, np.float32))
        return np.concatenate(feats).astype(np.float32)

    def action_masks(self) -> np.ndarray:
        c = self._cur()
        m = np.zeros(self.max_bays, bool)
        if c is None:
            return m
        teu = _teu(self.ll.types[c.type_id])
        reefer = self._is_reefer(c)
        for b in range(self.max_bays):
            if b >= self.vessel.bays or not self.bays[b].can_fit(teu):
                continue
            if reefer and b not in self.reefer_set:   # reefer cargo -> reefer bays only
                continue
            m[b] = True
        return m

    # ---- step ----
    def step(self, action: int):
        c = self._cur()
        if c is None:
            return self._obs(), 0.0, True, False, self._info(done=True)
        t = self.ll.types[c.type_id]
        teu = _teu(t)
        valid = self.action_masks()
        if not valid.any():                      # nowhere to place -> stop early
            return self._terminate("no_capacity")
        if action < 0 or action >= self.max_bays or not valid[action]:
            action = int(np.flatnonzero(valid)[0])   # fallback to a valid bay
        blocking = self.bays[action].place(c.pod, teu, t.weight)
        self.placed += 1
        self.ptr += 1
        # dense per-step shaping: penalize immediate overstow (sums to total overstow)
        step_r = -self.rw.overstow * blocking / max(self.target, 1)
        if self.ptr >= len(self.queue):
            return self._terminate("all_placed", base=step_r)
        return self._obs(), float(step_r), False, False, self._info(done=False)

    def _lcg(self) -> float:
        num = den = 0.0
        for bay in self.bays:
            for col in bay.cols:
                for (_, _, wt) in col:
                    num += wt * bay.pos; den += wt
        return num / den if den > 0 else 0.0

    def _terminate(self, outcome: str, base: float = 0.0):
        overstow = sum(b.overstow() for b in self.bays)
        util = self.placed / max(self.target, 1)
        lcg = self._lcg()
        stab = abs(lcg)
        unplaced = (self.target - self.placed) / max(self.target, 1)
        # overstow already penalized densely per step; terminal adds util/stability/fail
        term_r = (base + self.rw.util * util
                  - self.rw.stability * stab - self.rw.fail_penalty * unplaced)
        info = self._info(done=True)
        info.update(overstow=overstow, utilization=util, lcg=lcg,
                    stab_penalty=stab, terminal_outcome=outcome, reward=term_r)
        return self._obs(), float(term_r), True, False, info

    def _info(self, done: bool) -> dict:
        return {"placed": self.placed, "target": self.target,
                "instance": self.ll.name, "loaded_units": self.placed,
                "done": done}

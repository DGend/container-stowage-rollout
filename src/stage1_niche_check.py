# PWW-DISCLOSURE: public
"""B_2 stage-1 go/no-go: does GRPO beat ALL THREE strong baselines (greedy,
podbin, reference ALNS solution) at the topic-B starting point (w_s=2.0,
reefer active, reduced-grid 8x4x10)?

This is the decisive re-verification for goal.md's niche hypothesis. Unlike
topic B's separate audit_kpi.py (greedy/podbin only) and strong_baseline.py
(reference-only, on Vessel-S full loadlists -- a DIFFERENT problem instance
size than the reduced grid), this script evaluates GRPO against all three on
the SAME held-out seeds and the SAME reduced-grid config used throughout
paper/claim.md and paper/targets/targets.md.

Primary KPI = overstow (re-handling), per targets.md. Facts only -- no
success/failure verdict (that is /pw-verify's exclusive authority).

Result written to $PWW_RESULT_DIR/metrics.json and summary inputs, never to
topic B's result/ directory.
"""
from __future__ import annotations
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon
from sb3_contrib.common.wrappers import ActionMasker

TOPIC_B_SRC = Path(__file__).resolve().parent
if str(TOPIC_B_SRC) not in sys.path:
    sys.path.insert(0, str(TOPIC_B_SRC))

from stowage_benchmark import parse_vessel, parse_loadlist, BENCH, Vessel  # noqa: E402
sys.path.insert(0, str(Path.home() / "pww/claude/scripts"))  # 등록부 경유 데이터 경로(검수 D1, 2026-12-18; 같은 위치)
from pww_data import resolve  # noqa: E402
BENCH = Path(resolve("stowage-benchmark"))
from stowage_env import ContainerStowageEnv, RewardWeights  # noqa: E402
import grpo as G  # noqa: E402
from grpo import train_grpo  # noqa: E402
from baselines import evaluate, rollout, POLICIES  # noqa: E402

STAB = 2.0
TRAIN_SEEDS = range(8)           # seeds 0-7: GRPO training (n=8, topic B convention)
EVAL_SEEDS = tuple(range(8, 16))  # seeds 8-15: held-out, never used for training.
# n=8 (not 5): a 5-seed Wilcoxon signed-rank test cannot reach p<0.05 even in
# the best case (min two-sided p = 1/16 = 0.0625, confirmed by
# tests/test_stage1_niche_check.py). n=8 allows min p = 1/128 ~ 0.0078.
VS_TAG = "Low1"                 # single-instance reference plan under the reduced grid


def parse_reference_plan(tag: str):
    """Parse Larsen-Pacino's embedded [bay stack tier] reference placement for VS<tag>."""
    p = BENCH / "container_instances" / "Vessel_S" / f"VS{tag}.txt"
    lines = p.read_text().splitlines()
    types = {}
    ts = cs = False
    conts = []
    for l in lines:
        if l.startswith("# Transport"):
            ts = True
            continue
        if l.startswith("# Container"):
            ts = False
            cs = True
            continue
        if ts and l and not l.startswith("#"):
            f = l.split()
            types[int(f[0])] = (int(f[1]), int(f[2]))
        if cs and l and not l.startswith("#"):
            f = l.split()
            if len(f) >= 7:
                conts.append((int(f[1]), int(f[3]), int(f[4]), int(f[5]), int(f[2])))
    return conts, types


def per_seed_baseline(mk, act_fn, eval_seeds):
    """Per-held-out-seed overstow for a deterministic policy (greedy/podbin),
    matching the seed offset baselines.evaluate() uses internally (seed=1000+s)
    so this stays comparable to the aggregate evaluate() output."""
    vals = []
    for s in eval_seeds:
        env = mk(s)
        overstow, _, _, _ = rollout(env, act_fn=act_fn, seed=1000 + s)
        vals.append(overstow)
    return vals


def per_seed_grpo(mk, models, eval_seeds):
    """Per-held-out-seed overstow for GRPO, averaged across the 5 trained models
    at each eval seed -- gives one GRPO value per eval seed, paired with the
    baselines' per-seed values for a same-N statistical test."""
    vals = []
    for s in eval_seeds:
        per_model = []
        for model in models:
            env = mk(s)
            overstow, _, _, _ = rollout(env, model=model, seed=1000 + s)
            per_model.append(overstow)
        vals.append(float(np.mean(per_model)))
    return vals


def paired_test(grpo_vals, baseline_vals):
    """Wilcoxon signed-rank test on paired per-eval-seed overstow (GRPO vs one
    baseline). Returns None if all differences are zero (test undefined)."""
    diffs = np.array(grpo_vals) - np.array(baseline_vals)
    if np.all(diffs == 0):
        return {"statistic": None, "p_value": None, "note": "all paired differences zero"}
    stat, p = wilcoxon(grpo_vals, baseline_vals)
    wins = int(np.sum(np.array(grpo_vals) < np.array(baseline_vals)))
    return {"statistic": float(stat), "p_value": float(p), "grpo_win_count": wins, "n": len(grpo_vals)}


def reference_overstow(conts, types):
    """Exact discharge-simulation overstow for the reference [bay stack tier] plan."""
    cols = defaultdict(list)
    for ep, bay, stack, tier, tid in conts:
        length, wt = types[tid]
        teu = 2 if length == 40 else 1
        cols[(bay, stack)].append((tier, ep, teu, wt))
    tot = 0
    for col in cols.values():
        col.sort()
        stack = [(ep, teu, wt) for _, ep, teu, wt in col]
        for pod in sorted({p for p, _, _ in stack}):
            for i, (p, teu, wt) in enumerate(stack):
                if p == pod:
                    tot += sum(1 for (pd2, _, _) in stack[i + 1:] if pd2 > pod)
            stack = [(p, teu, wt) for (p, teu, wt) in stack if p != pod]
    return tot, len(conts)


def _reference_row():
    """Reference ALNS overstow-per-container, config-independent (fixed plan)."""
    conts, types = parse_reference_plan(VS_TAG)
    ref_ov, ref_n = reference_overstow(conts, types)
    return {
        "overstow": ref_ov,
        "n_containers": ref_n,
        "overstow_per_container": ref_ov / ref_n,
        "note": "Larsen-Pacino embedded reference plan on full Vessel-S VSLow1 "
                "(fixed regardless of reduced-grid config; not directly "
                "return/utilization-comparable, overstow-per-container is the "
                "only cross-scale-safe comparison).",
    }


def run_config(mc: int, stab: float, loadlists, reduced_vessel, reefer_bays=None):
    """Run greedy/podbin/GRPO comparison at one (mc, stability, reefer_bays)
    config point. Returns a metrics dict (no file I/O) so a sweep can call
    this repeatedly. reefer_bays=None uses the env's default (~25% of bays)."""
    G.VESSEL, G.MC, G.LOADLISTS = reduced_vessel, mc, loadlists

    def mk(seed):
        env = ContainerStowageEnv(
            reduced_vessel, loadlists, max_containers=mc,
            reward_weights=RewardWeights(stability=stab),
            rotation="round_robin", seed=seed, reefer_bays=reefer_bays,
        )
        return ActionMasker(env, lambda e: e.action_masks())

    rows = {}
    per_seed = {}
    for name in ("greedy", "podbin"):
        r = evaluate(mk, act_fn=POLICIES[name], seeds=EVAL_SEEDS)
        rows[name] = {k: r[k][0] for k in ("return", "overstow", "lcg", "utilization")}
        per_seed[name] = per_seed_baseline(mk, POLICIES[name], EVAL_SEEDS)

    # iters=8: topic B's train_grpo() default (grpo.py), reused as-is here.
    # No B_2-specific tuning or targets.md justification for this value --
    # inherited, not derived. If GRPO's absolute performance is ever
    # questioned, check this first.
    grpo_models = [train_grpo("mlp", stab, s, iters=8) for s in TRAIN_SEEDS]
    grp_runs = [evaluate(mk, model=m, seeds=EVAL_SEEDS) for m in grpo_models]
    rows["grpo"] = {
        k: float(np.mean([g[k][0] for g in grp_runs])) for k in ("return", "overstow", "lcg", "utilization")
    }
    rows["grpo_std"] = {
        k: float(np.std([g[k][0] for g in grp_runs])) for k in ("return", "overstow", "lcg", "utilization")
    }
    per_seed["grpo"] = per_seed_grpo(mk, grpo_models, EVAL_SEEDS)

    significance = {
        "grpo_vs_greedy": paired_test(per_seed["grpo"], per_seed["greedy"]),
        "grpo_vs_podbin": paired_test(per_seed["grpo"], per_seed["podbin"]),
    }

    rows["reference_alns"] = _reference_row()

    sig_greedy = significance["grpo_vs_greedy"]
    sig_podbin = significance["grpo_vs_podbin"]
    win_greedy = (rows["grpo"]["overstow"] < rows["greedy"]["overstow"]
                  and sig_greedy["p_value"] is not None and sig_greedy["p_value"] < 0.05)
    win_podbin = (rows["grpo"]["overstow"] < rows["podbin"]["overstow"]
                  and sig_podbin["p_value"] is not None and sig_podbin["p_value"] < 0.05)
    grpo_ov_per_cont = rows["grpo"]["overstow"] / mc
    win_reference = grpo_ov_per_cont < rows["reference_alns"]["overstow_per_container"]

    return {
        "primary_kpi": "overstow",
        "eval_seeds": list(EVAL_SEEDS),
        "train_seeds": list(TRAIN_SEEDS),
        "stability_weight": stab,
        "max_containers": mc,
        "load_factor": round(mc / (reduced_vessel.bays * reduced_vessel.stacks * reduced_vessel.tiers), 4),
        "config": f"reduced-grid-8x4x10-mc{mc}-ws{stab}",
        "results": rows,
        "per_seed_overstow": per_seed,
        "significance": significance,
        "grpo_beats_greedy_overstow_significant": bool(win_greedy),
        "grpo_beats_podbin_overstow_significant": bool(win_podbin),
        "grpo_beats_reference_overstow_per_container_descriptive_only": bool(win_reference),
        "grpo_beats_all_three": bool(win_greedy and win_podbin and win_reference),
        "note_reference_comparison": "reference ALNS comparison is NOT significance-tested "
                                      "(no paired seed structure, different problem instance "
                                      "size) -- descriptive only, per targets.md caveat.",
    }


def run(pww_result_dir: Path):
    """Stage-1 single-point run (kept for exp-001 reproducibility)."""
    reduced_vessel = Vessel("VS_r", 8, 4, 10, 0.1, [])
    loadlists = [
        parse_loadlist(BENCH / "container_instances" / "Vessel_S" / f"VSLow{i}.txt")
        for i in (1, 2, 3)
    ]
    metrics = run_config(mc=200, stab=STAB, loadlists=loadlists, reduced_vessel=reduced_vessel)
    pww_result_dir.mkdir(parents=True, exist_ok=True)
    (pww_result_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    print(f"저장: {pww_result_dir}/metrics.json")


def main():
    result_dir = os.environ.get("PWW_RESULT_DIR")
    if not result_dir:
        raise SystemExit("PWW_RESULT_DIR not set — refusing to write to a hardcoded path (Iron Law 2)")
    run(Path(result_dir))


if __name__ == "__main__":
    main()

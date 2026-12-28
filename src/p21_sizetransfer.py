# PWW-DISCLOSURE: public
"""exp-024p 판별 실험: 4·8·12베이에서 배운 베이 토큰 정책을 처음 보는 16베이에 재학습 없이 쓰면 규칙을 넘는가.

왜: 기존 정책은 입출력이 베이 수에 묶여 배가 바뀌면 다시 배워야 한다(가장 가까운 두 연구도 큰 배에는 재학습이 필요하다고 적었다).
방법: base(토큰 구조만) · full(열별 적재 내용·무게·무게중심을 더함) 은 4·8·12베이에서만 배운다. ppo16 은 기존 MLP PPO 를 시험할 16베이에서
  처음부터 배운 비교 대상이다(유리한 쪽). 셋의 학습량은 환경 스텝으로 맞춘다: 에피소드 길이가 배 크기마다 달라 에피소드 수로는 맞지 않는다.
데이터: 학습 VSLow1·3. 시험 VSLow2 시드 500-563(400-463 은 exp-021 이 같은 구성에서 이미 써서 피한다). VSLow2 항차는 이미 여러 번 봤으므로 여기 결과는 방법을 고르는 데만 쓴다.
컨테이너 수는 베이당 18개(8베이 144개인 exp-014 와 같은 밀도). 판정 기준: paper/targets/prereg-exp-024p.md. 판정은 하지 않는다(Iron Law 2).
usage: p21_sizetransfer.py run <base|full|ppo16> <seed> [--smoke] | rules | summary <exp-id 접두어> [학습 시드 수, 기본 4] | selftest
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p0_reeval import (Vessel, ContainerStowageEnv, RewardWeights, ActionMasker, RULES, episode, lex_key,  # noqa: E402
                       STACKS, TIERS, load_lls)
from p20_baytoken import policy_cls, wrap  # noqa: E402

TRAIN_LISTS, EVAL_LISTS = ("VSLow1", "VSLow3"), ("VSLow2",)
TRAIN_BAYS, TEST_BAYS, MAX_BAYS = (4, 8, 12), (16, 8), 16   # 16 = 처음 보는 크기(주 결과), 8 = 배운 크기(진단)
PER_BAY, WS = 18, 2.0
STEPS = 24000 * 144            # exp-014 의 8베이 24,000 에피소드와 같은 환경 스텝
CKPTS = (0, STEPS // 4, STEPS)
EVAL_SEEDS = tuple(range(500, 564))
SMOKE_SEEDS = (400, 401)       # 배선 점검이 시험 시드를 미리 보지 않게 한다
RULE_NAMES = ("podbin", "podbin_near", "podbin_greedyfb")
METHODS = ("base", "full", "ppo16")
N_SEEDS = 4                    # 사전 등록의 보류 분기는 summary 에 8 을 준다


def raw_env(B, lists, seed, max_bays):
    return ContainerStowageEnv(Vessel(f"VS_p21_{B}", B, STACKS, TIERS, 0.1, []), load_lls(lists), max_containers=PER_BAY * B,
                               max_bays=max_bays, reward_weights=RewardWeights(stability=WS), rotation="round_robin", seed=seed)


def masked(env):
    return ActionMasker(env, lambda e: e.action_masks())


def mixed_env(feats, seed):
    """에피소드마다 4 → 8 → 12베이를 돌아가며 쓰는 학습 환경. 관측·행동은 최대 베이 수로 채워 크기가 같다."""
    import gymnasium as gym

    class Mixed(gym.Env):
        def __init__(self):
            self.envs = [wrap(raw_env(B, TRAIN_LISTS, seed * 100 + B, MAX_BAYS), feats) for B in TRAIN_BAYS]
            self.i, self.cur = -1, self.envs[0]
            self.observation_space, self.action_space = self.cur.observation_space, self.cur.action_space

        def reset(self, *, seed=None, options=None):
            self.i += 1
            self.cur = self.envs[self.i % len(self.envs)]
            return self.cur.reset(seed=seed)

        def step(self, a):
            return self.cur.step(a)

        def action_masks(self):
            return self.cur.action_masks()
    return Mixed()


def eval_env(method, B, s):
    if method in ("base", "full"):
        return masked(wrap(raw_env(B, EVAL_LISTS, s, MAX_BAYS), method))
    return masked(raw_env(B, EVAL_LISTS, s, B))   # 규칙(목표 베이 = POD mod 베이 수)과 기존 PPO 는 실제 베이 수로


def run(method, seed, save_to, ckpts=CKPTS, seeds=EVAL_SEEDS):
    import torch
    from sb3_contrib import MaskablePPO
    torch.set_num_threads(1)
    kw = dict(seed=seed, verbose=0, n_steps=2048, batch_size=256, device="cpu")   # 세 방법 모두 exp-014 의 PPO 설정(튜닝 없음)
    if method == "ppo16":
        model = MaskablePPO("MlpPolicy", masked(raw_env(16, TRAIN_LISTS, seed, 16)),
                            policy_kwargs=dict(net_arch=[128, 128], activation_fn=torch.nn.Tanh), **kw)
        tests = (16,)                              # 다른 베이 수에는 넣을 수 없다
    else:
        model = MaskablePPO(policy_cls(), masked(mixed_env(method, seed)), policy_kwargs=dict(feats=method), **kw)
        tests = TEST_BAYS
    out, train = [], 0.0
    for ck in ckpts:
        t = time.perf_counter()
        if ck > model.num_timesteps:
            model.learn(ck - model.num_timesteps, reset_num_timesteps=False)
        train += time.perf_counter() - t
        out.append(dict(target_steps=ck, env_steps=int(model.num_timesteps), grad_updates=int(model._n_updates), train_seconds=train,
                        runs={str(B): [episode(eval_env(method, B, s), model=model, seed=1000 + s) for s in seeds] for B in tests}))
    model.save(save_to)      # 종료 규칙을 바꾼 재평가에 다시 배우지 않고 쓴다
    return dict(method=method, seed=seed, params=sum(p.numel() for p in model.policy.parameters()), ckpts=out)


def rules(seeds=EVAL_SEEDS):
    return {str(B): {n: [episode(eval_env("rule", B, s), act_fn=RULES[n], seed=1000 + s) for s in seeds] for n in RULE_NAMES}
            for B in TEST_BAYS}


def cmp_matrix(models, ref):
    """모델 × 인스턴스의 사전식 비교(+1 모델 승, 0, -1). ref 는 규칙(인스턴스 목록) 또는 모델별 목록."""
    refs = ref if isinstance(ref[0], list) else [ref] * len(models)
    return np.array([[int(lex_key(x) < lex_key(y)) - int(lex_key(x) > lex_key(y)) for x, y in zip(m, r)] for m, r in zip(models, refs)], float)


def net_ci(M, n=5000):
    """순우세(모델별 비교의 평균)와, 모델·인스턴스를 함께 재표집한 95% 구간(exp-023 과 같은 방식)."""
    r = np.random.default_rng(0)
    k, q = M.shape
    b = [M[np.ix_(r.integers(0, k, k), r.integers(0, q, q))].mean() for _ in range(n)]
    return dict(net=float(M.mean()), ci95=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))],
                per_model=[float(x) for x in M.mean(1)])


def summary(raw, rule):
    """raw: 방법 → 모델별 실행. 사전 등록 키는 최상위의 평평한 키."""
    mean = lambda rs: {k: float(np.mean([x[k] for x in rs])) for k in ("overstow", "ov_per", "unplaced", "lcg", "ret")}
    pts, last = {}, {}
    for m, jobs in raw.items():
        for ci, c in enumerate(jobs[0]["ckpts"]):
            for B in c["runs"]:
                mods = [j["ckpts"][ci]["runs"][B] for j in jobs]
                pts[f"{m}/steps{c['target_steps']}/bays{B}"] = dict(
                    means=mean([x for r in mods for x in r]), per_model_overstow=[mean(r)["overstow"] for r in mods],
                    vs={n: net_ci(cmp_matrix(mods, rule[B][n])) for n in RULE_NAMES})
                last[(m, B)] = mods
    out = {}
    for m in ("base", "full"):
        v = [pts[f"{m}/steps{raw[m][0]['ckpts'][-1]['target_steps']}/bays16"]["vs"][n] for n in RULE_NAMES]
        out[f"T1_{m}_min_net"] = min(x["net"] for x in v)
        out[f"T1_{m}_min_ci_low"] = min(x["ci95"][0] for x in v)
        d = net_ci(cmp_matrix(last[(m, "16")], last[("ppo16", "16")]))
        out[f"T2_{m}_vs_ppo16_net"], out[f"T2_{m}_vs_ppo16_ci95"] = d["net"], d["ci95"]
    d = net_ci(cmp_matrix(last[("full", "16")], last[("base", "16")]))
    out["T3_full_vs_base_net"], out["T3_full_vs_base_ci95"] = d["net"], d["ci95"]
    return dict(out, points=pts, rules={B: {n: mean(r) for n, r in v.items()} for B, v in rule.items()})


def selftest():
    assert not set(TRAIN_LISTS) & set(EVAL_LISTS) and 16 not in TRAIN_BAYS and not set(EVAL_SEEDS) & set(range(500))   # 앞 실험은 463 까지 썼다
    for s in (400, 401):      # 토큰 정책과 규칙이 같은 화물 목록을 받는다(최대 베이 수를 달리 줘도)
        a, b = eval_env("base", 8, s), eval_env("rule", 8, s)
        a.reset(seed=1000 + s); b.reset(seed=1000 + s)
        assert [c.type_id for c in a.unwrapped.queue] == [c.type_id for c in b.unwrapped.queue]
        assert [c.pod for c in a.unwrapped.queue] == [c.pod for c in b.unwrapped.queue]
    e = mixed_env("full", 0); seen = []
    for _ in range(4):
        e.reset(); seen.append(e.cur.unwrapped.vessel.bays); assert len(e.cur.unwrapped.queue) == PER_BAY * seen[-1]
    assert seen == [4, 8, 12, 4]
    good, bad = dict(unplaced=0, lcg=0, overstow=1), dict(unplaced=1, lcg=0, overstow=0)
    M = cmp_matrix([[good, bad], [good, good]], [bad, bad])
    assert M.tolist() == [[1, 0], [1, 1]] and net_ci(M)["net"] == 0.75
    assert cmp_matrix([[good], [bad]], [[bad], [bad]]).tolist() == [[1], [0]]
    print("selftest ok")


if __name__ == "__main__":
    cmd, args, smoke = sys.argv[1], [a for a in sys.argv[2:] if a != "--smoke"], "--smoke" in sys.argv
    if cmd == "selftest":
        selftest(); sys.exit()
    rd = Path(os.environ["PWW_RESULT_DIR"])
    if cmd == "run":
        o = run(args[0], int(args[1]), rd / "model.zip", *(((0, 2048, 4096), SMOKE_SEEDS) if smoke else ()))
        (rd / "raw.json").write_text(json.dumps(o))
        r = o["ckpts"][-1]["runs"]["16"]
        m = dict(method=o["method"], seed=o["seed"], params=o["params"], sota_axes_applicable=["overstow_mean"],
                 **{k: o["ckpts"][-1][k] for k in ("env_steps", "grad_updates", "train_seconds")},
                 **{f"{k}_mean": float(np.mean([x[k] for x in r])) for k in ("overstow", "unplaced", "lcg")})
    elif cmd == "rules":
        o = rules(SMOKE_SEEDS if smoke else EVAL_SEEDS)
        (rd / "raw.json").write_text(json.dumps(o))
        m = dict(points={f"bays{B}/{n}": {k: float(np.mean([x[k] for x in r])) for k in ("overstow", "unplaced", "lcg")}
                         for B, v in o.items() for n, r in v.items()}, sota_axes_na="규칙만 잰 참조값")
    else:
        load = lambda name: json.loads((rd.parent / f"{args[0]}-{name}" / "raw.json").read_text())
        n = 1 if smoke else int(args[1]) if len(args) > 1 else N_SEEDS
        m = summary({k: [load(f"{k}-s{s}") for s in range(n)] for k in METHODS}, load("rules"))
        m["n_train_seeds"] = n
        m["sota_axes_na"] = "판별 실험의 묶음 비교. 축 값은 개별 실행에 있다"
    (rd / "metrics.json").write_text(json.dumps(m, indent=1))
    print(json.dumps({k: v for k, v in m.items() if k != "points"}))

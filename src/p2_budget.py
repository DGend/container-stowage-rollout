"""exp-008 (재투고 X1·X3·X4·X10, 2026-12-17): 학습 예산 곡선, PPO 비교기, 규칙 모방(BC) → GRPO, 계산 시간.

왜: 두 심사자가 공통으로 "240 에피소드는 미학습과 학습 한계를 가를 수 없다"고 했다(X1). R1 은 다른 RL 알고리즘(X3),
R2 는 정책 클래스가 규칙을 표현할 수 있는지 BC → RL 로 보라고 했다(X4). R1 은 계산 시간도 요구했다(X10).
설계:
  - config 2개: 실행 가능(mc144, TEU 비 0.75)과 원고 앵커(mc200, TEU 비 1.05). 둘 다 bays8, w_s=2.0.
  - 방법 3개 × 학습 시드 8개: grpo(무작위 초기화), bc_grpo(podbin 행동 복제로 초기화 뒤 GRPO), ppo(MaskablePPO, 같은 에피소드 예산).
  - 한 실행에서 체크포인트(에피소드 0·240·2400·24000 = 0×·1×·10×·100×)마다 새 held-out 64 인스턴스(P0 와 같은 시드 100-163)로 평가.
  - 사전 등록(결과 전, 2026-12-17): 100× 예산에서도 GRPO 가 실행 가능 config 에서 podbin 을 사전식으로 유의하게 못 이기면
    "예산 부족" 설명은 기각된다. bc 체크포인트(0 에피소드 RL)가 podbin 과 대등하지 않으면 정책 클래스·관측 설계 한계다.
판정은 하지 않는다(Iron Law 2).
"""
from __future__ import annotations
import json, os, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from p0_reeval import load_lls, TRAIN_LISTS, EVAL_LISTS  # noqa: E402
from p0_reeval import (BENCH, Vessel, parse_loadlist, ContainerStowageEnv, RewardWeights, ActionMasker,  # noqa: E402
                       G, RULES, episode, compare, NEW_EVAL, STACKS, TIERS)

CONFIGS = [dict(key="feasible/mc144_ws2.0", bays=8, mc=144, ws=2.0),
           dict(key="anchor/mc200_ws2.0", bays=8, mc=200, ws=2.0)]
METHODS = ("grpo", "bc_grpo", "ppo")
TRAIN_SEEDS = range(8)
GROUPS, GSIZE = 5, 6                       # GRPO 한 반복 = 30 에피소드 (원고와 같다)
CKPT_EPISODES = (0, 240, 2400, 24000)      # 0×(초기/BC) · 1×(원고) · 10× · 100×
BC_EPISODES = 240                          # 규칙 시연 수 = 1× 예산과 같다. 체크포인트 라벨은 RL 에피소드만 센다: bc_grpo 는 모든 체크포인트에서 시연 240 에피소드를 더 쓴다(100× 에서 +1%)


def setup(cfg):
    vessel = Vessel(f"VS_p2_{cfg['bays']}", cfg["bays"], STACKS, TIERS, 0.1, [])
    G.VESSEL, G.MC, G.LOADLISTS = vessel, cfg["mc"], load_lls(TRAIN_LISTS)
    lls = load_lls(EVAL_LISTS)   # 평가 env 전용(학습은 G.make_env)

    def mk_eval(seed):
        env = ContainerStowageEnv(vessel, lls, max_containers=cfg["mc"], reward_weights=RewardWeights(stability=cfg["ws"]),
                                  rotation="round_robin", seed=seed)
        return ActionMasker(env, lambda e: e.action_masks())

    def mk_train(seed):   # 학습은 grpo.make_env 와 같은 설정(rotation random)
        return G.make_env(cfg["ws"], seed)
    return mk_eval, mk_train


def evaluate(mk_eval, policy):
    t0 = time.perf_counter()
    runs = [episode(mk_eval(s), model=policy, seed=1000 + s) for s in NEW_EVAL]
    return runs, (time.perf_counter() - t0) / len(NEW_EVAL)


def behaviour_clone(policy, mk_train, rng, n_episodes=BC_EPISODES, epochs=30):
    """podbin 시연으로 마스크 교차 엔트로피 학습."""
    import torch
    O, A, M = [], [], []
    for _ in range(n_episodes):
        env = mk_train(int(rng.integers(1 << 30)))
        obs, _ = env.reset(seed=int(rng.integers(1 << 30)))
        while True:
            m = env.action_masks()
            if not m.any():
                obs, _, term, trunc, _ = env.step(0)
            else:
                a = RULES["podbin"](env, m, rng)
                O.append(obs.copy()); A.append(a); M.append(m.copy())
                obs, _, term, trunc, _ = env.step(a)
            if term or trunc:
                break
    O = torch.as_tensor(np.array(O), dtype=torch.float32); A = torch.as_tensor(A); M = torch.as_tensor(np.array(M))
    opt = torch.optim.Adam(policy.parameters(), lr=1e-3)
    idx = np.arange(len(A))
    for _ in range(epochs):
        rng.shuffle(idx)
        for s in range(0, len(idx), 512):
            b = idx[s:s + 512]
            lg = torch.where(M[b], policy.logits(O[b]), torch.full((len(b), M.shape[1]), G.NEG))
            loss = torch.nn.functional.cross_entropy(lg, A[b])
            opt.zero_grad(); loss.backward(); opt.step()
    return len(A)


def grpo_steps(policy, mk_train, rng, opt, n_iters, epochs=4, clip=0.2, ent=0.01):
    """grpo.train_grpo 의 반복 본체와 같다(초기 정책을 밖에서 받도록 떼어 냄)."""
    import torch
    for _ in range(n_iters):
        O, A, M, LP, ADV = [], [], [], [], []
        for _ in range(GROUPS):
            env = mk_train(int(rng.integers(1 << 30)))
            inst = int(rng.integers(1 << 30))
            eps = [G._collect(env, policy, inst) for _ in range(GSIZE)]
            Rs = np.array([R for _, R in eps], np.float32)
            adv = (Rs - Rs.mean()) / (Rs.std() + 1e-6)
            for (tr, _), a in zip(eps, adv):
                for (obs, act, mask, lp) in tr:
                    O.append(obs); A.append(act); M.append(mask); LP.append(lp); ADV.append(a)
        if not O:
            continue
        O = torch.as_tensor(np.array(O), dtype=torch.float32); A = torch.as_tensor(A); M = torch.as_tensor(np.array(M))
        LP = torch.as_tensor(LP, dtype=torch.float32); ADV = torch.as_tensor(ADV, dtype=torch.float32)
        idx = np.arange(len(A))
        for _ in range(epochs):
            rng.shuffle(idx)
            for s in range(0, len(idx), 512):
                b = idx[s:s + 512]
                lg = torch.where(M[b], policy.logits(O[b]), torch.full_like(policy.logits(O[b]), G.NEG))
                dist = torch.distributions.Categorical(logits=lg)
                ratio = torch.exp(dist.log_prob(A[b]) - LP[b])
                loss = -torch.min(ratio * ADV[b], torch.clamp(ratio, 1 - clip, 1 + clip) * ADV[b]).mean() - ent * dist.entropy().mean()
                opt.zero_grad(); loss.backward(); opt.step()


def run_grpo(cfg, seed, bc):
    import torch
    torch.set_num_threads(1)
    mk_eval, mk_train = setup(cfg)
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    probe = mk_train(seed); o, _ = probe.reset(seed=seed)
    policy = G.MlpPolicy(o.shape[0], probe.max_bays)
    opt = torch.optim.Adam(policy.parameters(), lr=3e-4)
    out, train_s, done_ep = [], 0.0, 0
    if bc:
        t0 = time.perf_counter(); n = behaviour_clone(policy, mk_train, rng); train_s += time.perf_counter() - t0
    for ck in CKPT_EPISODES:
        it = (ck - done_ep) // (GROUPS * GSIZE)
        t0 = time.perf_counter(); grpo_steps(policy, mk_train, rng, opt, it); train_s += time.perf_counter() - t0
        done_ep = ck
        runs, inf_s = evaluate(mk_eval, policy)
        out.append(dict(episodes=ck, train_seconds=train_s, infer_seconds_per_episode=inf_s, runs=runs))
    return out


def run_ppo(cfg, seed):
    """MaskablePPO, 같은 MLP 크기(128-128 tanh). 에피소드 수로 예산을 맞춘다(콜백으로 체크포인트)."""
    import torch
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.callbacks import BaseCallback
    torch.set_num_threads(1)
    mk_eval, mk_train = setup(cfg)
    env = ActionMasker(mk_train(seed), lambda e: e.action_masks())
    model = MaskablePPO("MlpPolicy", env, seed=seed, verbose=0, n_steps=2048, batch_size=256,
                        policy_kwargs=dict(net_arch=[128, 128], activation_fn=torch.nn.Tanh))

    class Pol:   # episode() 가 부르는 predict 인터페이스
        def predict(self, obs, action_masks, deterministic=True):
            return model.predict(obs, action_masks=action_masks, deterministic=deterministic)

    out, state = [], {"ep": 0, "t0": time.perf_counter(), "train": 0.0}
    pending = list(CKPT_EPISODES)

    def snap():
        state["train"] += time.perf_counter() - state["t0"]
        runs, inf_s = evaluate(mk_eval, Pol())
        out.append(dict(episodes=pending.pop(0), train_seconds=state["train"], infer_seconds_per_episode=inf_s, runs=runs))
        state["t0"] = time.perf_counter()

    class CB(BaseCallback):
        def _on_step(self):
            state["ep"] += int(sum(self.locals["dones"]))
            while pending and state["ep"] >= pending[0]:
                snap()
            return bool(pending)

    snap()   # 0 에피소드
    model.learn(total_timesteps=10 ** 9, callback=CB())
    return out


def job(args):
    cfg, method, seed = args
    t0 = time.perf_counter()
    res = run_ppo(cfg, seed) if method == "ppo" else run_grpo(cfg, seed, bc=(method == "bc_grpo"))
    return dict(cfg=cfg["key"], method=method, seed=seed, wall=time.perf_counter() - t0, ckpts=res)


def rules_block(cfg):
    mk_eval, _ = setup(cfg)
    out = {}
    for name, fn in RULES.items():
        t0 = time.perf_counter()
        runs = [episode(mk_eval(s), act_fn=fn, seed=1000 + s) for s in NEW_EVAL]
        out[name] = dict(runs=runs, seconds_per_episode=(time.perf_counter() - t0) / len(NEW_EVAL))
    return cfg["key"], out


def summarize(raw, rules):
    rng = np.random.default_rng(0)
    S = {}
    for cfg in CONFIGS:
        k = cfg["key"]; S[k] = {"rules": {n: {m: float(np.mean([x[m] for x in r["runs"]])) for m in ("overstow", "unplaced", "lcg", "ret")}
                                          | {"seconds_per_episode": r["seconds_per_episode"]} for n, r in rules[k].items()}, "methods": {}}
        for meth in METHODS:
            jobs = [j for j in raw if j["cfg"] == k and j["method"] == meth]
            rows = []
            for ci, ck in enumerate(CKPT_EPISODES):
                per = [j["ckpts"][ci]["runs"] for j in jobs]
                g = [{m: float(np.mean([p[i][m] for p in per])) for m in ("overstow", "ov_per", "unplaced", "lcg", "ret")}
                     for i in range(len(NEW_EVAL))]
                row = dict(episodes=ck, means={m: float(np.mean([x[m] for x in g])) for m in g[0]},
                           per_model_overstow=[float(np.mean([x["overstow"] for x in p])) for p in per],
                           train_seconds_mean=float(np.mean([j["ckpts"][ci]["train_seconds"] for j in jobs])),
                           infer_seconds_per_episode=float(np.mean([j["ckpts"][ci]["infer_seconds_per_episode"] for j in jobs])),
                           vs={n: compare(g, rules[k][n]["runs"], rng) for n in ("podbin", "podbin_greedyfb")})
                rows.append(row)
            S[k]["methods"][meth] = rows
    return S


def main():
    rd = os.environ.get("PWW_RESULT_DIR")
    if not rd:
        raise SystemExit("PWW_RESULT_DIR not set (Iron Law 2)")
    rd = Path(rd); rd.mkdir(parents=True, exist_ok=True)
    global CKPT_EPISODES, CONFIGS, TRAIN_SEEDS
    if "--smoke" in sys.argv:
        CKPT_EPISODES, CONFIGS, TRAIN_SEEDS = (0, 60), CONFIGS[:1], range(2)
    jobs = [(c, m, s) for c in CONFIGS for m in METHODS for s in TRAIN_SEEDS]
    with Pool(min(len(jobs) + len(CONFIGS), 60)) as pool:
        rr = pool.map_async(rules_block, CONFIGS)
        raw = pool.map(job, jobs)
        rules = dict(rr.get())
    (rd / "raw.json").write_text(json.dumps(dict(raw=raw, rules=rules)))
    S = summarize(raw, rules)
    (rd / "metrics.json").write_text(json.dumps(dict(ckpt_episodes=CKPT_EPISODES, eval_seeds=list(NEW_EVAL), points=S), indent=1))
    print(f"저장: {rd}/metrics.json")


if __name__ == "__main__":
    main()

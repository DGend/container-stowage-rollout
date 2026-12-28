# PWW-DISCLOSURE: public
"""베이 토큰 정책: 베이 수가 달라도 같은 가중치로 쓰는 마스크 PPO 정책.

왜: 기존 정책은 입력(6+5B)과 출력(B)이 베이 수 B 에 묶여 다른 크기의 배에 쓸 수 없고, 같은 조건의 베이도 번호마다 따로 배운다.
구조: logit_b = f(화물, 토큰_b, 전역), 전역 = 토큰 임베딩의 평균 + 무게중심. f 를 모든 베이가 공유하므로 베이 순서를 바꾸면 확률도
같은 순서로 바뀐다(순열 등변). 안정성은 베이 위치에 달려 있어 위치를 토큰에 넣는다(넣지 않으면 무게중심을 구별하지 못한다).
feats="base": 기존 관측의 5개 값 + 위치만 쓴다(구조 효과만 본다). feats="full": 열별 적재 내용·베이 무게·현재 무게중심을 더한다(정보 효과).
usage: p20_baytoken.py   (자체 점검: 등변성, 크기 이식, 기존 관측과의 일치)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p0_reeval import STACKS, TIERS  # noqa: E402

N_CARGO, N_GLOBAL = 6, 2          # 기존 화물 특징 6개 · (무게중심, 적재 무게 비율)
N_TOK = {"base": 7, "full": 7 + STACKS * TIERS + 1}   # 존재 표시 + 기존 5개 + 위치 (+ 열별 POD 격자 + 베이 무게)


def tokens(env, feats, old=None):
    """관측 벡터 [화물 6 | 전역 2 | 토큰 max_bays × N_TOK]. 없는 베이는 0."""
    e, B, M = env, env.vessel.bays, env.max_bays
    old = e._obs() if old is None else old   # 래퍼는 환경이 방금 낸 관측을 넘긴다(다시 계산하지 않는다)
    T = np.zeros((M, N_TOK[feats]), np.float32)
    T[:B, 0] = 1.0
    T[:B, 1:6] = old[N_CARGO:].reshape(M, 5)[:B]
    T[:B, 6] = e._bay_pos
    g = np.zeros(N_GLOBAL, np.float32)
    if feats == "full":
        cap_w = e.maxW * STACKS * TIERS
        w = np.array([sum(x[2] for col in b.cols for x in col) for b in e.bays])
        for i, b in enumerate(e.bays):
            # 열을 정렬해 같은 적재 상태를 같은 입력으로 만든다. 20ft 는 1칸, 40ft 는 2칸을 같은 POD 로 채운다(LIFO 순서 보존)
            # ponytail: 두 가지를 잃는다. 높이·맨 위 POD 가 같은 열끼리는 순서가 다음 차단 수를 바꿀 수 있고(검수 탐침에서 베이 결정
            # 53,938개 중 39개), 같은 POD 의 20ft 2개와 40ft 1개를 구별하지 못한다. 문제가 되면 열 번호와 개수를 토큰에 넣는다
            cols = sorted(([x[0] / e.P for x in col for _ in range(x[1])] for col in b.cols), reverse=True)
            for j, c in enumerate(cols):
                T[i, 7 + j * TIERS:7 + j * TIERS + len(c)] = c
        T[:B, -1] = w / cap_w
        g[:] = e._lcg(), w.sum() / (cap_w * B)
    return np.concatenate([old[:N_CARGO], g, T.ravel()]).astype(np.float32)


def wrap(env, feats):
    import gymnasium as gym

    class BayTokens(gym.ObservationWrapper):
        def __init__(self, e):
            super().__init__(e)
            n = N_CARGO + N_GLOBAL + e.max_bays * N_TOK[feats]
            self.observation_space = gym.spaces.Box(-5.0, 5.0, (n,), np.float32)

        def action_masks(self):
            return self.env.action_masks()

        def observation(self, obs):
            return tokens(self.env.unwrapped, feats, obs)
    return BayTokens(env)


def policy_cls():
    import torch
    from torch import nn
    from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy

    class Net(nn.Module):
        """sb3 의 mlp_extractor 자리: 정책 쪽은 베이별 logit 을, 가치 쪽은 전역 임베딩을 낸다."""
        def __init__(self, n_tok, d):
            super().__init__()
            mlp = lambda i, o: nn.Sequential(nn.Linear(i, d), nn.Tanh(), nn.Linear(d, o))
            self.n_tok, self.latent_dim_vf = n_tok, d
            self.embed = nn.Sequential(mlp(n_tok + N_CARGO, d), nn.Tanh())
            self.score = mlp(2 * d + N_CARGO + N_GLOBAL, 1)
            self.value = nn.Sequential(mlp(d + N_CARGO + N_GLOBAL, d), nn.Tanh())

        def parts(self, x):
            ctx, T = x[:, :N_CARGO + N_GLOBAL], x[:, N_CARGO + N_GLOBAL:].reshape(len(x), -1, self.n_tok)
            on = T[..., :1]
            h = self.embed(torch.cat([T, ctx[:, None, :N_CARGO].expand(-1, T.shape[1], -1)], -1)) * on
            return ctx, h, torch.cat([h.sum(1) / on.sum(1).clamp(min=1), ctx], -1)   # 평균이라 베이 수에 값의 크기가 매이지 않는다

        def forward_actor(self, x):
            ctx, h, g = self.parts(x)
            return self.score(torch.cat([h, g[:, None].expand(-1, h.shape[1], -1)], -1)).squeeze(-1)

        def forward_critic(self, x):
            return self.value(self.parts(x)[2])

        def forward(self, x):
            return self.forward_actor(x), self.forward_critic(x)

    class BayTokenPolicy(MaskableActorCriticPolicy):
        def __init__(self, *a, feats="base", width=64, **k):
            self.feats, self.width = feats, width
            super().__init__(*a, **k)

        def _build_mlp_extractor(self):
            self.mlp_extractor = Net(N_TOK[self.feats], self.width)
            self.mlp_extractor.latent_dim_pi = self.action_space.n

        def _build(self, lr_schedule):
            super()._build(lr_schedule)
            self.action_net = nn.Identity()       # 베이별 logit 이 이미 출력이다(고정 크기 출력층을 두지 않는다)
            self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)
    return BayTokenPolicy


def _selfcheck():
    import time
    import torch
    from sb3_contrib import MaskablePPO
    from p21_sizetransfer import TRAIN_LISTS, masked, raw_env

    def mk(B, feats, seed=0):
        return masked(wrap(raw_env(B, TRAIN_LISTS, seed, 16), feats))
    for feats in N_TOK:
        m = MaskablePPO(policy_cls(), mk(8, feats), n_steps=256, batch_size=64, seed=0, device="cpu", policy_kwargs=dict(feats=feats))
        before = [p.detach().clone() for p in m.policy.parameters()]
        t = time.time(); m.learn(1024); dt = time.time() - t
        assert all((a != b).any() for a, b in zip(before, m.policy.parameters())), "갱신되지 않는 가중치가 있다"
        for B in (4, 8, 16):                      # 같은 가중치가 처음 보는 베이 수에서 끝까지 돈다
            env = mk(B, feats, 1); obs, _ = env.reset(seed=5); done = False; r = np.random.default_rng(0)
            while not done:
                mask, old = env.action_masks(), env.unwrapped._obs()
                T = obs[N_CARGO + N_GLOBAL:].reshape(16, -1)
                assert np.array_equal(obs[:N_CARGO], old[:N_CARGO]) and np.array_equal(T[:B, 1:6], old[N_CARGO:].reshape(16, 5)[:B]) \
                    and not T[B:].any(), "기존 관측과 다르다"
                perm = np.r_[r.permutation(B), np.arange(B, 16)]
                k = N_CARGO + N_GLOBAL
                po = np.concatenate([obs[:k], obs[k:].reshape(16, -1)[perm].ravel()])
                with torch.no_grad():
                    d = [m.policy.get_distribution(torch.as_tensor(o[None]), action_masks=q[None]).distribution.probs[0].numpy()
                         for o, q in ((obs, mask), (po, mask[perm]))] if mask.any() else None
                if d:
                    assert np.allclose(d[0][perm], d[1], atol=1e-5), "순열 등변이 깨졌다"
                a = int(m.predict(obs, action_masks=mask, deterministic=True)[0]) if mask.any() else 0
                obs, _, done, _, info = env.step(a)
            print(f"{feats:5s} B={B:2d} 끝까지 실행, 배치 {info['placed']}/{info['target']}")
        print(f"{feats:5s} 가중치 {sum(p.numel() for p in m.policy.parameters())}개, 1024 스텝 {dt:.1f}초, 등변성·이식 OK")


if __name__ == "__main__":
    _selfcheck()

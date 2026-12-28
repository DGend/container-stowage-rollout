# PWW-DISCLOSURE: exp-024p 결과를 본 뒤, 이 비교의 결과를 보기 전에 등록했다(paper/targets/prereg-exp-024q.md). 새 학습 없음.
"""exp-024q: exp-024p 의 저장 모델을 (1) 못 놓는 화물만 건너뛰는 종료 규칙과 (2) 16베이에서도 모든 베이를 쓰는 규칙으로 다시 비교한다.

왜: 양하항이 최대 12곳이라 podbin 계열(목표 = POD mod 베이 수)은 16베이에서 4개 베이를 목표로 삼지 않는다. exp-024p 의 승리가
정책의 힘인지 규칙의 이 약점인지 가른다. podbin 과의 승패는 256개 중 240개가 미적재로 갈려 종료 규칙도 바꿔 본다.
usage: p22_strongrules.py [--smoke] | selftest
"""
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p21_sizetransfer as P21  # noqa: E402
from p0_reeval import RULES, episode  # noqa: E402
from p15_skip_eval import SkipEnv  # noqa: E402

RESULT = Path(__file__).resolve().parents[1] / "result"
KEEP = ("overstow", "unplaced", "lcg")
N_PODS = 12     # 적재 목록에 나오는 양하항 1~12


def lcg_after(env, b, c, teu):
    """b 에 놓은 뒤 |무게중심|. 규칙의 동률 처리에만 쓴다."""
    ws = [(x[2], bay.pos) for bay in env.bays for col in bay.cols for x in col] + [(env.ll.types[c.type_id].weight, env.bays[b].pos)]
    return abs(sum(w * p for w, p in ws) / sum(w for w, _ in ws))


def cur(env):
    c = env._cur()
    return c, 2 if env.ll.types[c.type_id].length == 40 else 1


def act_greedy_lcg(env, mask, rng):
    """최소 차단, 동률이면 무게중심이 가장 가운데로 오는 베이."""
    c, teu = cur(env)
    return int(min(np.flatnonzero(mask), key=lambda b: (env.bays[b].peek_blocking(c.pod, teu), lcg_after(env, b, c, teu))))


def act_tight(env, mask, rng):
    """최소 차단, 다음은 맨 위 POD 와의 차이가 가장 작은 열(빈 열은 마지막), 다음은 무게중심."""
    c, teu = cur(env)

    def key(b):
        bay = env.bays[b]; col = bay.cols[bay._choose_col(c.pod, teu)]
        return bay.peek_blocking(c.pod, teu), abs(col[-1][0] - c.pod) if col else N_PODS, lcg_after(env, b, c, teu)
    return int(min(np.flatnonzero(mask), key=key))


def owned(pod, B):
    """POD 에 나눠 준 베이들. 모든 베이가 어떤 POD 의 것이 되고 모든 POD 가 베이를 하나 이상 갖는다."""
    return [b for b in range(B) if b * N_PODS // B == pod - 1 or (pod - 1) * B // N_PODS == b]


def act_podspread(env, mask, rng):
    """podbin 을 베이 수에 맞게 고친 규칙: 나눠 받은 베이 중 여유가 가장 큰 곳, 막히면 greedy."""
    c, _ = cur(env)
    ok = [b for b in owned(c.pod, len(env.bays)) if mask[b]]
    return max(ok, key=lambda b: env.bays[b].cap() - env.bays[b].teu_used()) if ok else RULES["greedy"](env, mask, rng)


ALL = {**RULES, "greedy_lcg": act_greedy_lcg, "tight": act_tight, "podspread": act_podspread}


def job(a):
    who, name, B, mode, seeds = a
    import torch
    torch.set_num_threads(1)
    kw, method = dict(act_fn=ALL.get(name)), "rule"
    if who == "model":
        from sb3_contrib import MaskablePPO
        method = name.split("-")[0]
        kw = dict(model=MaskablePPO.load(RESULT / f"exp-024p-{name}" / "model.zip", device="cpu"))
    out = []
    for s in seeds:
        e = P21.eval_env(method, B, s)
        if mode == "skip":
            e.unwrapped.__class__ = SkipEnv
        r = episode(e, seed=1000 + s, **kw)
        out.append({k: r[k] for k in KEEP})
    return f"{name}|{B}|{mode}", out


def summary(raw, seeds):
    """등록 키는 최상위의 평평한 키. repro_mismatch 는 원래 종료 규칙에서 exp-024p 저장값과 다른 인스턴스 수."""
    m, mean = {}, lambda rs: {k: float(np.mean([x[k] for x in rs])) for k in KEEP}
    mods = lambda k, B, mode: [raw[f"{k}-s{s}|{B}|{mode}"] for s in range(P21.N_SEEDS)]
    pts = {k: mean(v) for k, v in raw.items() if k.split("|")[0] in ALL}
    for k in P21.METHODS:
        for B in ((16,) if k == "ppo16" else P21.TEST_BAYS):
            for mode in ("orig", "skip"):
                M = mods(k, B, mode); vs = {}
                for n in ALL:
                    R = raw[f"{n}|{B}|{mode}"]
                    vs[n] = dict(P21.net_ci(P21.cmp_matrix(M, R)),
                                 decided_by_unplaced=int(sum(x["unplaced"] != y["unplaced"] for r in M for x, y in zip(r, R))))
                pts[f"{k}|{B}|{mode}"] = dict(means=mean([x for r in M for x in r]), vs=vs)
                m[f"S_{k}_bays{B}_{mode}_min_net"] = min(v["net"] for v in vs.values())
                m[f"S_{k}_bays{B}_{mode}_min_ci_low"] = min(v["ci95"][0] for v in vs.values())
    for k in ("base", "full"):
        d = P21.net_ci(P21.cmp_matrix(mods(k, 16, "skip"), mods("ppo16", 16, "skip")))
        m[f"S_{k}_vs_ppo16_skip_net"], m[f"S_{k}_vs_ppo16_skip_ci95"] = d["net"], d["ci95"]
    if tuple(seeds) == P21.EVAL_SEEDS:
        old = {f"{n}|{B}|orig": v for B, r in json.loads((RESULT / "exp-024p-rules/raw.json").read_text()).items() for n, v in r.items()}
        for k in P21.METHODS:
            for s in range(P21.N_SEEDS):
                c = json.loads((RESULT / f"exp-024p-{k}-s{s}/raw.json").read_text())["ckpts"][-1]["runs"]
                old.update({f"{k}-s{s}|{B}|orig": v for B, v in c.items()})
        m["repro_checked"] = sum(len(v) for v in old.values())
        m["repro_mismatch"] = sum(any(x[q] != y[q] for q in KEEP) for k, v in old.items() for x, y in zip(v, raw[k]))
    return dict(m, points=pts)


def main(seeds, procs=12):
    names = [("rule", n) for n in ALL] + [("model", f"{k}-s{s}") for k in P21.METHODS for s in range(P21.N_SEEDS)]
    jobs = [(w, n, B, mode, seeds) for B in P21.TEST_BAYS for w, n in names if not (n.startswith("ppo16") and B != 16)
            for mode in ("orig", "skip")]
    with Pool(procs) as p:
        return dict(p.imap_unordered(job, jobs, chunksize=1))


def selftest():
    for B in (8, 16):
        assert set().union(*[owned(p, B) for p in range(1, N_PODS + 1)]) == set(range(B)) and all(owned(p, B) for p in range(1, N_PODS + 1))
        for n in ("greedy_lcg", "tight", "podspread"):
            e = P21.eval_env("rule", B, 400); e.reset(seed=1400); u = e.unwrapped; done = False
            assert {c.pod for c in u.queue} <= set(range(1, N_PODS + 1))
            while not done:
                m = e.action_masks()
                a = ALL[n](u, m, None) if m.any() else 0
                if m.any():
                    assert m[a]
                    if n != "podspread":      # 최소 차단을 고른다
                        c, teu = cur(u)
                        assert u.bays[a].peek_blocking(c.pod, teu) == min(u.bays[b].peek_blocking(c.pod, teu) for b in np.flatnonzero(m))
                        want, wt = lcg_after(u, a, c, teu), u.placed
                    _, _, done, _, _ = e.step(a)
                    if n != "podspread" and u.placed == wt + 1:
                        assert abs(want - abs(u._lcg())) < 1e-9
                else:
                    _, _, done, _, _ = e.step(0)
    print("selftest ok")


if __name__ == "__main__":
    if "selftest" in sys.argv:
        selftest(); sys.exit()
    rd = Path(os.environ["PWW_RESULT_DIR"])
    seeds = P21.SMOKE_SEEDS if "--smoke" in sys.argv else P21.EVAL_SEEDS
    raw = main(seeds)
    (rd / "raw.json").write_text(json.dumps(raw))
    m = dict(summary(raw, seeds), sota_axes_na="exp-024p 모델의 재비교. 축 값은 개별 실행에 있다")
    (rd / "metrics.json").write_text(json.dumps(m, indent=1))
    print(json.dumps({k: v for k, v in m.items() if k != "points"}))

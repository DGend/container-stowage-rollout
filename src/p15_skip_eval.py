"""exp-022: 조기 종료(no_capacity) 민감도. 놓을 베이가 없는 컨테이너만 건너뛰는 규칙으로 다시 평가한다.
# PWW-DISCLOSURE: exp-014·019·021 결과를 본 뒤, 건너뛰기 결과를 보기 전에 등록했다(paper/targets/prereg-exp-022-skip.md).
왜: 원래 환경은 하나라도 못 놓으면 에피소드를 끝내 뒤에 남은 화물 전부를 미적재로 센다. 승패가 그 규칙에서 나온 것인지 가른다.
학습은 원래 환경 그대로다. 정책 파일이 남아 있지 않아 같은 시드로 다시 학습하고, 원래 규칙의 평가가 저장값과 같은지로 재현을 확인한다.
usage: p15_skip_eval.py [--selftest | --smoke]
"""
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p13_budget_axes as P13  # noqa: E402
import p14_contrasts as C  # noqa: E402
from p0_reeval import ContainerStowageEnv, episode, holm, RULES  # noqa: E402

P8, P2 = P13.P8, P13.P2
ST = "heldout_VSLow2"
SEEDS = {"exp-014": range(200, 264), "exp-021": range(400, 464)}
CFGS = {"exp-014": {"bays8_mc144": P8.CFG}, "exp-021": {c["key"]: c for c in P13.CONFIGS}}
KEEP = ("overstow", "unplaced", "lcg")


class SkipEnv(ContainerStowageEnv):
    """현재 컨테이너를 놓을 베이가 없으면 그것만 건너뛴다. 미적재 = 목표 - 놓은 수라 건너뛴 수와 같다."""

    def _skip(self):
        while self._cur() is not None and not self.action_masks().any():
            self.ptr += 1

    def reset(self, **kw):
        super().reset(**kw); self._skip()
        return self._obs(), self._info(done=False)

    def step(self, action):
        obs, r, term, trunc, info = super().step(action)
        if term:
            return obs, r, term, trunc, info
        self._skip()
        if self._cur() is None:
            return self._terminate("skipped_rest", base=r)
        return self._obs(), r, False, False, info


def skipping(mk_eval):
    def mk(item):
        e = mk_eval(item); e.unwrapped.__class__ = SkipEnv   # 상태는 그대로 두고 종료 규칙만 바꾼다
        return e
    return mk


def both(mk_eval, seeds, **who):
    return {name: [{k: x[k] for k in KEEP} for x in (episode(mk((ST, s)), seed=1000 + s, **who) for s in seeds)]
            for name, mk in (("orig", mk_eval), ("skip", skipping(mk_eval)))}


def rule_job(a):
    src, key, cfg, item_set, lists, seeds = a
    P8.SETS = {item_set: lists}
    mk0, _ = P8.setup(cfg)
    mk = lambda it: mk0((item_set, it[1]))  # noqa: E731
    return src, key, item_set, {n: both(mk, seeds, act_fn=RULES[n]) for n in C.STRONG}


def policy_job(a):
    src, key, cfg, method, seed, ckpts = a
    P8.SETS = {ST: ("VSLow2",)}   # 같은 작업자가 먼저 돌린 rule_job(VSHigh)이 바꿔 둔 값을 되돌린다
    P2.CKPT_EPISODES = ckpts
    P2.evaluate = lambda mk, pol: (both(mk, SEEDS[src], model=pol), 0.0)
    return src, key, method, seed, P2.job((cfg, method, seed))["ckpts"]


def plan(stored):
    """미적재가 있던 (정책, 예산)만 다시 학습한다. 24000 이 필요 없으면 2400 에서 멈춘다."""
    jobs = []
    for src, data in stored.items():
        for key, (_, by) in data.items():
            for m, ck in by.items():
                for s in range(len(ck)):
                    need = [e for e in (2400, 24000) if any(r["unplaced"] > 0 for r in C.seeds_at(ck, e, ST)[s])]
                    if need:
                        jobs.append((src, key, CFGS[src][key], m, s, (0, 2400, 24000) if 24000 in need else (0, 2400)))
    return sorted(jobs, key=lambda j: (-len(j[5]), j[3] != "ppo", -j[2]["mc"]))


def same(a, b):
    return all(x[k] == y[k] for x, y in zip(a, b) for k in ("overstow", "unplaced"))


def verdicts(data):
    """24000 에피소드의 정책 대 규칙 판정. 방법마다 (구성 × 규칙) 가족으로 Holm(exp-021 A1 과 같은 가족 구성)."""
    cells = {}
    for key, (rules, by) in data.items():
        for m, ck in by.items():
            g = C.mean_policy(C.seeds_at(ck, 24000, ST))
            for n in C.STRONG:   # 무승부를 뺀 ±1 의 부호 뒤집기 검정은 부호 검정과 같다
                s = C.s_vec(g, [r for r in rules[n] if r["set"] == ST])
                cells[f"{key}|{m}|{n}"] = dict(win=int((s > 0).sum()), loss=int((s < 0).sum()), p_sign=C.exact_p(s))
    for m in {k.split("|")[1] for k in cells}:
        fam = [c for k, c in cells.items() if k.split("|")[1] == m]
        for c, p in zip(fam, holm([c["p_sign"] for c in fam])):
            c["p_holm"] = p; c["verdict"] = "ns" if p >= 0.05 else ("win" if c["win"] > c["loss"] else "loss")
    return cells


def selftest():
    # 한 작업자가 VSHigh 규칙 작업 뒤 정책 작업을 받아도 돌아야 한다(2026-12-22 첫 실행이 여기서 멈췄다). 학습 0 에피소드
    rule_job(("exp-019", "bays8_mc144", P8.CFG, "confirm_VSHigh", ("VSHigh1", "VSHigh2", "VSHigh3"), [300]))
    assert len(policy_job(("exp-021", "k", CFGS["exp-021"]["portbay/bays4_mc72"], "grpo", 0, (0,)))[4][0]["runs"]["skip"]) == 64
    # 판정이 exp-021 이 저장한 승패·p 와 같다
    S = json.loads((C.RES / "exp-021-budget-axes" / "metrics.json").read_text())["points"]
    for k, c in verdicts(C.load("exp-021")).items():
        key, m, n = k.split("|"); x = S[key][ST]["methods"][m][-1]["vs"][n]["lex_tauNone"]
        assert (c["win"], c["loss"]) == (x["grpo_wins"], x["rule_wins"]) and abs(c["p_holm"] - x["p_holm"]) < 1e-9, (k, c, x)
    P8.SETS = {ST: ("VSLow2",)}
    mk, _ = P8.setup(CFGS["exp-021"]["portbay/bays16_mc288"])
    for s in (400, 401):
        r = both(mk, [s], act_fn=RULES["podbin"])
        assert r["orig"][0]["unplaced"] > 0 and r["skip"][0]["unplaced"] < r["orig"][0]["unplaced"], r   # 종료가 있던 실행은 더 싣는다
        r = both(mk, [s], act_fn=RULES["podbin_near"])
        assert r["orig"] == r["skip"] and r["orig"][0]["unplaced"] == 0, r                              # 종료가 없던 실행은 그대로다
    e = skipping(mk)((ST, 400)).unwrapped; e.reset(seed=1400); skipped = 0; done = False
    rng = np.random.default_rng(0)
    while not done:   # 건너뛴 컨테이너는 정말 놓을 곳이 없었고, 놓은 수 + 건너뛴 수 = 목표
        before = e.ptr; assert e.action_masks().any()
        _, _, done, _, info = e.step(RULES["podbin"](e, e.action_masks(), rng)); skipped += e.ptr - before - 1
    assert info["placed"] + skipped == info["target"] == 288 and e.ptr == 288, (info, skipped)
    print("selftest ok")


def main(smoke):
    rd = Path(os.environ["PWW_RESULT_DIR"]); (rd / "jobs").mkdir(parents=True, exist_ok=True)
    stored = {src: C.load(src) for src in CFGS}
    jobs = plan(stored)
    rj = [(src, key, cfg, ST, ("VSLow2",), SEEDS[src]) for src, cs in CFGS.items() for key, cfg in cs.items()]
    rj += [("exp-019", "bays8_mc144", P8.CFG, "confirm_VSHigh", ("VSHigh1", "VSHigh2", "VSHigh3"), range(300, 364)),
           ("exp-019", "bays8_mc144", P8.CFG, "seen_VSLow2", ("VSLow2",), range(300, 364))]
    if smoke:
        jobs = [j for j in jobs if len(j[5]) == 2][-2:]
    print(f"다시 학습 {len(jobs)}개(24000 까지 {sum(len(j[5]) == 3 for j in jobs)}개)", flush=True)
    P8.SETS = {ST: ("VSLow2",)}
    mismatch, n_checked, rules_out = [], 0, {}
    with Pool(int(os.environ.get("P13_PROCS", "28"))) as pool:
        for src, key, st, out in pool.imap_unordered(rule_job, rj, chunksize=1):
            old = (stored[src][key] if src in stored else C.load(src)[key])[0]
            for n, r in out.items():
                n_checked += 1
                if not same(r["orig"], [x for x in old[n] if x["set"] == st]):
                    mismatch.append(f"{src}|{key}|{st}|{n}")
            rules_out[f"{src}|{key}|{st}"] = out
        (rd / "rules.json").write_text(json.dumps(rules_out))
        new = {}
        for i, (src, key, m, s, cks) in enumerate(pool.imap_unordered(policy_job, jobs, chunksize=1), 1):
            (rd / "jobs" / f"{src}-{key.replace('/', '_')}-{m}-{s}.json").write_text(json.dumps(cks))
            for ck in cks:
                n_checked += 1
                if not same(ck["runs"]["orig"], C.seeds_at(stored[src][key][1][m], ck["episodes"], ST)[s]):
                    mismatch.append(f"{src}|{key}|{m}|{s}|{ck['episodes']}")
                new[src, key, m, s, ck["episodes"]] = ck["runs"]["skip"]
            print(f"PWW_PROGRESS {i}/{len(jobs)}", flush=True)
    before = {src: verdicts(d) for src, d in stored.items()}
    tag = lambda runs: [dict(r, set=ST) for r in runs]  # noqa: E731
    skip = {}
    for src, data in stored.items():   # 다시 학습하지 않은 칸은 미적재 0 이라 저장값이 곧 건너뛰기 값이다
        skip[src] = {}
        for key, (_, by) in data.items():
            R = {n: tag(r["skip"]) for n, r in rules_out[f"{src}|{key}|{ST}"].items()}
            B = {m: [[dict(episodes=c["episodes"], runs=tag(new[src, key, m, s, c["episodes"]]) if (src, key, m, s, c["episodes"]) in new else c["runs"])
                      for c in seed_ck] for s, seed_ck in enumerate(ck)] for m, ck in by.items()}
            skip[src][key] = (R, B)
    after = {src: verdicts(d) for src, d in skip.items()}
    C.load = lambda src: skip[src]
    changed = [f"{src}|{k}: {before[src][k]['verdict']} -> {after[src][k]['verdict']}" for src in before for k in before[src]
               if before[src][k]["verdict"] != after[src][k]["verdict"]]
    mean = lambda runs, k: float(np.mean([r[k] for r in runs]))  # noqa: E731
    out = dict(repro=dict(checked=n_checked, mismatched=len(mismatch), which=mismatch), n_cells=sum(len(v) for v in before.values()),
               n_verdict_changed=len(changed), changed=changed, verdict_orig=before, verdict_skip=after,
               contrasts_skip={src: C.contrasts(src) for src in skip},
               rule_means={k: {n: {v: {q: mean(r[v], q) for q in KEEP} for v in ("orig", "skip")} for n, r in o.items()} for k, o in rules_out.items()},
               policy_means_skip={f"{src}|{key}|{m}|{e}": {q: mean(C.mean_policy(C.seeds_at(ck, e, ST)), q) for q in KEEP}
                                  for src, d in skip.items() for key, (_, by) in d.items() for m, ck in by.items() for e in (2400, 24000)})
    out["n_met_skip"] = {src: {f: sum(x["met"] for x in c.values()) for f, c in v.items()} for src, v in out["contrasts_skip"].items()}
    (rd / "metrics.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("repro", "n_cells", "n_verdict_changed", "changed", "n_met_skip")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else main("--smoke" in sys.argv)

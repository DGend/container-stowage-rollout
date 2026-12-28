# PWW-DISCLOSURE: 벤치마크의 release(이미 실린 화물)를 실을 화물로 섞어 온 결함을 찾은 뒤, 그 영향을 재려고 등록했다(paper/targets/prereg-exp-028.md). 새 학습 없음.
"""exp-028: 실을 화물만으로 다시 뽑으면 기존 결론이 유지되는가.

적재 목록 파일에서 위치(bay stack tier slot)가 적힌 컨테이너는 원논문의 release, 곧 이미 배에 실려 있는 화물이다(Larsen & Pacino 표 1 과 TEU 일치).
지금까지는 이를 섞어 추출했다. 같은 시드에서 두 가지 목록으로 같은 비교를 한다.
  mixed  지금까지의 방식(전부)      load  위치가 없는, 새로 실을 화물만
비교: (1) 규칙 7종과 exp-024p 저장 모델(섞인 목록에서 배움), VSLow2 (2) 남은 화물을 아는 rollout 의 여지, 학습용 항차.
이미 실린 화물이 차지한 자리는 다루지 않는다(축소한 배는 비어서 출발한다). 이 한계는 그대로 남는다.
usage: p26_loadonly.py [--smoke] | selftest
"""
import json
import os
import sys
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p21_sizetransfer as P21  # noqa: E402
import p22_strongrules as P22  # noqa: E402
import p24_headroom as P24  # noqa: E402
from p0_reeval import load_lls  # noqa: E402

SEEDS = tuple(range(700, 764))      # 두 항차 모두에서 처음 쓰는 시드
LISTS = ("mixed", "load")
RELEASE_TEU = {"VSLow1": 2583, "VSLow2": 2858, "VSLow3": 3403}      # 원논문 표 1
MODELS = [(m, s, B) for m, Bs in (("base", (8, 16)), ("full", (8, 16)), ("ppo16", (16,))) for s in range(P21.N_SEEDS) for B in Bs]


def load_only(names):
    return [replace(l, containers=c, n_containers=len(c)) for l in load_lls(names) for c in [[x for x in l.containers if x.placement is None]]]


def use(which):
    P21.load_lls = P24.load_lls = load_lls if which == "mixed" else load_only


def job(a):
    kind, which, *x = a
    use(which)
    if kind == "head":
        mc, s = x
        e, pool, grp, taken = P24.make(mc, s)
        reef = np.array([b in e.reefer_set for b in range(P24.BAYS)])
        return a, {n: dict(zip(("overstow", "unplaced"), P24.run(pool, grp, taken, e._bay_pos, reef, n, 0, s))) for n in ("tight", "known")}
    who, name, B, seeds = x
    return a, P22.job((who, name, B, "skip", seeds))[1]


def tasks(seeds):
    out = []
    for w in LISTS:
        out += [("eval", w, "model", f"{m}-s{s}", B, seeds) for m, s, B in MODELS]
        out += [("eval", w, "rule", n, B, seeds) for n in P22.ALL for B in P21.TEST_BAYS]
        out += [("head", w, mc, s) for mc in P24.LOADS for s in seeds]
    return out


def summary(res):
    m, pts = {}, {}
    mean = lambda rs: {k: float(np.mean([r[k] for r in rs])) for k in ("overstow", "unplaced")}
    for w in LISTS:
        ev = {(a[3], a[4]): v for a, v in res if a[0] == "eval" and a[1] == w}
        for (n, B), v in ev.items():
            pts[f"{w}|{n}|{B}"] = mean(v)
        for meth, Bs in (("base", (8, 16)), ("full", (8, 16)), ("ppo16", (16,))):
            for B in Bs:
                c = P21.net_ci(P21.cmp_matrix([ev[(f"{meth}-s{s}", B)] for s in range(P21.N_SEEDS)], ev[("tight", B)]))
                m[f"L_{w}_{meth}_bays{B}_vs_tight_net"], m[f"L_{w}_{meth}_bays{B}_vs_tight_ci95"] = c["net"], c["ci95"]
        for B in P21.TEST_BAYS:
            for n in P22.ALL:
                if n != "tight":
                    c = P21.net_ci(P21.cmp_matrix([ev[("tight", B)]], ev[(n, B)]))
                    m[f"L_{w}_tight_vs_{n}_bays{B}_net"], m[f"L_{w}_tight_vs_{n}_bays{B}_ci95"] = c["net"], c["ci95"]
        raw = [(a[2], a[3], 0.0, {n: dict(v[k], lcg=0.0, deviations=0) for n, k in (("tight", "tight"), ("known", "known"), ("sampled", "tight"))})
               for a, v in res if a[0] == "head" and a[1] == w]
        h = P24.summary(raw); hp = h.pop("points")
        m |= {k.replace("H_known", f"H_{w}_known"): v for k, v in h.items() if "known" in k}
        pts |= {f"{w}|head|{k}": {n: v[n] for n in ("tight", "known")} for k, v in hp.items()}
    return dict(m, points=pts)


def selftest():
    for l in load_lls(tuple(RELEASE_TEU)):
        rel = [c for c in l.containers if c.placement is not None]
        assert sum(2 if l.types[c.type_id].length == 40 else 1 for c in rel) == RELEASE_TEU[l.name], l.name
    for l in load_only(tuple(RELEASE_TEU)):
        assert l.n_containers == len(l.containers) >= P21.PER_BAY * 16 and all(c.placement is None for c in l.containers)
    for w in LISTS:
        use(w)
        q = P21.raw_env(16, ("VSLow2",), 0, 16); q.reset(seed=1)
        assert len(q.queue) == 288 and any(c.placement for c in q.queue) == (w == "mixed")
    print("selftest ok")


if __name__ == "__main__":
    if "selftest" in sys.argv:
        selftest(); sys.exit()
    rd = Path(os.environ["PWW_RESULT_DIR"])
    seeds = (0, 1) if "--smoke" in sys.argv else SEEDS
    ts = tasks(seeds)
    with Pool(20) as p:
        res = p.map(job, sorted(ts, key=lambda t: t[2] != "model"), chunksize=1)
    (rd / "raw.json").write_text(json.dumps(res))
    (rd / "metrics.json").write_text(json.dumps(dict(summary(res), sota_axes_na="자료 결함의 영향 점검. 새 학습 없음"), indent=1))

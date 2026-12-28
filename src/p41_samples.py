# PWW-DISCLOSURE: exp-046·047 의 결과와 주장 비평(2026-12-26)을 본 뒤 설계했다. 목록은 exp-044·046 과 같고 시드가 새것이다. 등록: paper/targets/prereg-exp-048.md
"""exp-048: 표본을 네 배로 늘리면 문턱이 필요 없어지는가. 표본 64·256 과 문턱 유무를 rand 8×4·16×4 에서 잰다. 학습은 없다.

usage: p41_samples.py [--smoke] | selftest          환경 변수 P41_PROCS: 프로세스 수(기본 16)
"""
import json
import os
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p39_scale as E  # noqa: E402

FIRST, N, BOOT = 1100000, 36, 5000
KW = {"soft": {}} | {f"{k}{m}": dict(m=m, z=z) for m in (64, 256) for k, z in (("ungated", 0.), ("solution", E.Z))}
ARMS = {"rand8x4": tuple(KW), "rand16x4": tuple(a for a in KW if a != "solution256")}      # 16×4 의 solution256 은 물음에 필요 없고 약 95 CPU 시간이 들어 뺐다
PAIRS = {"quarter": ("ungated256", "solution64"), "at256": ("ungated256", "solution256"), "at64": ("ungated64", "solution64")}
MAIN = ("rand16x4_quarter", "rand8x4_quarter", "rand8x4_at256")          # 판정하는 대비 셋. at64 는 앞선 결과의 반복이라 보고만 한다


def summary(raw, names, n):
    """앞 팔 − 뒤 팔 > 0 이면 뒤가 싸다. 구간은 목록 → 항차로 묶어 다시 뽑고 판정 3개로 보정한다(98.33%). W 의 정의는 exp-046 과 같다."""
    m, rng, L = {}, np.random.default_rng(0), len(names); q = 5 / len(MAIN) / 2
    draws = [(rng.integers(0, L, L)[:, None], rng.integers(0, n, (L, n))) for _ in range(BOOT)]
    for c, arms in ARMS.items():
        J = {(j["arm"], j["name"], j["i"]): j for j in raw if j["cell"] == c}; mc = next(iter(J.values()))["n"]; bar = mc / 184
        A = {a: np.array([[J[a, x, i]["out"] for i in range(n)] for x in names], float) for a in arms}; C = {a: E.cost(o, mc) for a, o in A.items()}
        for a, o in A.items():
            m |= {f"{c}_{a}_{k}": float(v) for k, v in zip(("unplaced", "overstow", "lcg", "decision_s"), o.mean((0, 1)))} | {f"{c}_{a}_C": float(C[a].mean())}
        for k, (u, w) in PAIRS.items():
            if w not in arms:
                continue
            D = C[u] - C[w]; by = D.mean(1); lo, hi = np.percentile([D[l, v].mean() for l, v in draws], (q, 100 - q)); t = f"{c}_{k}"
            m |= {t: float(D.mean()), f"{t}_ci": [float(lo), float(hi)], f"{t}_lists_better": int((by > 0).sum())} | {f"{t}_{x}": float(y) for x, y in zip(names, by)}
            if t in MAIN:       # W: 문턱 쪽이 뚜렷이 싸다. close: 문턱 쪽이 bar(화물 184개에 1)보다 더 비싸지 않다. more: 문턱 없이 표본을 늘린 쪽이 싸다
                harm = any(A[w][..., j].mean() > A[u][..., j].mean() for j in (0, 1))
                m |= {f"{t}_harm": int(harm), f"{t}_W": int(lo > 0 and D.mean() >= max(bar, .1 * C[u].mean()) and (by > 0).sum() >= 5 and not harm),
                      f"{t}_close": int(lo > -bar), f"{t}_more": int(hi < 0)}
    return m


def run(jobs, path):
    """끝난 일을 한 줄씩 바로 적는다. 몇 시간짜리라 중간에 끊겨도 끝난 항차가 남는다. 다시 돌리면 남은 일만 한다(일마다 난수 열쇠가 정해져 있어 값이 같다)."""
    raw = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []; done = {(j["cell"], j["name"], j["i"], j["arm"]) for j in raw}
    todo = [j for j in jobs if j[:4] not in done]
    with get_context("fork").Pool(int(os.environ.get("P41_PROCS", 16))) as p, path.open("a") as f:
        for r in p.imap_unordered(E.job, todo, chunksize=1):
            raw.append(r); f.write(json.dumps(r) + "\n"); f.flush()
            if len(raw) % 50 == 0 or len(raw) == len(jobs):
                print(f"PWW_PROGRESS {len(raw)}/{len(jobs)}", flush=True)
    return raw


def main(smoke):
    names, first, n = (("VSLow1", "VSLow3"), E.X.FIRST["dev"], 1) if smoke else (E.NAMES, FIRST, N)      # 배선 점검은 학습 목록·개발 시드만
    J = [(c, x, i, a, "soft", KW[a] | (dict(m=4) if smoke and a != "soft" else {}), first, n) for i in range(n) for c in ARMS for x in names for a in ARMS[c]]
    J.sort(key=lambda j: -E.CELLS[j[0]][1] * j[5].get("m", 0)); rd = Path(os.environ["PWW_RESULT_DIR"]); raw = run(J, rd / "rows.jsonl")
    (rd / "raw.json").write_text(json.dumps(raw))
    m = summary(raw, names, n) | {f"{c}_dropped_{x}": next(j["dropped"] for j in raw if (j["cell"], j["name"]) == (c, x)) for c in ARMS for x in names}
    (rd / "metrics.json").write_text(json.dumps(m | {"sota_axes_na": "같은 내다보기에서 표본 수와 문턱만 바꾼 비교"}, indent=1))


def selftest():
    names = tuple("abcdef"); fake = lambda val: [dict(cell=c, name=x, i=i, arm=a, n=184, out=[0, val[a], 0., 0.]) for c in ARMS for x in names for i in range(3) for a in ARMS[c]]
    val = {"soft": 9, "ungated64": 8, "solution64": 5, "ungated256": 6, "solution256": 7}; m = summary(fake(val), names, 3); v = lambda t: tuple(m[f"rand8x4_{t}{k}"] for k in ("", "_W", "_close", "_more"))
    assert v("quarter") == (1, 1, 1, 0) and v("at256") == (-1, 0, 0, 1) and "rand8x4_at64_W" not in m and "rand16x4_at256" not in m
    m = summary(fake(val | {"solution64": 5.5}), names, 3); assert v("quarter") == (.5, 0, 1, 0)              # 최소 폭에 못 미치면 W 는 0
    # exp-046 의 항차 하나에서 표본 64 의 두 팔이 같은 값을 낸다(이득을 다시 재는 probe 를 꺼도 선택은 같다)
    old = {(j["arm"], j["name"], j["i"]): j["out"] for j in json.loads((Path(__file__).resolve().parents[1] / "result/exp-046-scale/raw.json").read_text()) if j["cell"] == "rand8x4"}
    for a, b in (("ungated64", "ungated"), ("solution64", "solution")):
        assert E.job(("rand8x4", "VLLow3", 0, a, "soft", KW[a], E.FIRST, 1))["out"][:3] == old[b, "VLLow3", 0][:3], a
    print("selftest ok")


if __name__ == "__main__":
    selftest() if "selftest" in sys.argv else main("--smoke" in sys.argv)

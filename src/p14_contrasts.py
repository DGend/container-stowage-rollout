"""설정 간 직접 대조와 시드·인스턴스 동시 재표집(새 학습·평가 없음, 기록된 raw 만 읽는다).
# PWW-DISCLOSURE: contrasts 의 D1~D3 는 exp-021 결과 전에 등록했다(paper/targets/prereg-exp-021-contrasts.md). exp-014 에 같은 계산을 한 칸과
# resample 전체는 결과를 본 뒤의 사후 분석이다(exp-019 심사 20261222-185319 지적 [3.3]).
usage: p14_contrasts.py contrasts | resample | --selftest
  contrasts  s = 정책 대 규칙의 사전식 승패(+1/0/-1), 효과 = 두 설정의 s 차이의 인스턴스 평균. 부호 뒤집기 검정은 표본을 뽑지 않고
             합의 분포를 합성곱으로 정확히 구한다. 가족(D1 18, D2 9, D3 18)마다 따로 Holm. 충족 = p_holm < 0.05 그리고 |효과| ≥ 0.28.
  resample   학습 시드와 인스턴스를 함께 재표집한 (정책 - 규칙) 평균 overstow·미적재 차이의 95% 구간, 학습 시드별 승:패.
"""
import json
import os
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p0_reeval import holm, lex_key  # noqa: E402

RES = Path(__file__).resolve().parents[1] / "result"
STRONG = ("podbin", "podbin_near", "podbin_greedyfb")
MIN_EFFECT, CI_DRAWS = 0.28, 10000


def null_dist(d):
    """인스턴스마다 차이의 부호를 무작위로 뒤집을 때 합의 정확한 분포(합 = -총합 .. +총합)."""
    d = np.abs(np.asarray(d, int)); dist = np.ones(1)
    for x in d[d > 0]:
        k = np.zeros(2 * x + 1); k[0] = k[-1] = 0.5
        dist = np.convolve(dist, k)
    return dist


def exact_p(d):
    d = np.asarray(d, int); dist = null_dist(d); tot = np.abs(d).sum()
    return float(min(1.0, dist[np.abs(np.arange(-tot, tot + 1)) >= abs(d.sum())].sum()))


def s_vec(g, b):
    return np.array([int(lex_key(x) < lex_key(y)) - int(lex_key(x) > lex_key(y)) for x, y in zip(g, b)])


def load(src):
    """{구성: (규칙 {이름: 실행}, {방법: 시드별 체크포인트 목록})}"""
    if src == "exp-021":
        rd = RES / "exp-021-budget-axes"
        rules = {k: r for k, r, _ in json.loads((rd / "rules.json").read_text())}
        raw = [json.loads(f.read_text()) for f in sorted((rd / "jobs").glob("*.json"))]
    else:
        d = json.loads((RES / {"exp-014": "exp-014-heldout-confirm", "exp-019": "exp-019-ruleprior-confirm"}[src] / "raw.json").read_text())
        raw = d["raw"]; rules = {"bays8_mc144": d["rules"]}
        for r in raw:
            r["cfg"] = "bays8_mc144"
    out = {}
    for c, rr in rules.items():
        by = {}
        for j in sorted((j for j in raw if j["cfg"] == c), key=lambda j: j["seed"]):
            by.setdefault(j["method"], []).append(j["ckpts"])
        assert all(len(v) == 8 for v in by.values()), {k: len(v) for k, v in by.items()}
        out[c] = (rr, by)
    return out


def seeds_at(ckpts, ep, st):
    """학습 시드별 실행 목록(예산 ep, 평가 세트 st)."""
    return [[r for r in next(c for c in s if c["episodes"] == ep)["runs"] if r["set"] == st] for s in ckpts]


def mean_policy(per):
    return [{k: float(np.mean([p[i][k] for p in per])) for k in ("overstow", "unplaced", "lcg")} for i in range(len(per[0]))]


def effect(d, rng):
    d = np.asarray(d); bs = d[rng.integers(0, len(d), (CI_DRAWS, len(d)))].mean(1)
    return dict(effect=float(d.mean()), ci95=np.percentile(bs, [2.5, 97.5]).tolist(), p=exact_p(d))


def contrasts(src, st="heldout_VSLow2"):
    rng = np.random.default_rng(0); fam = {"D1_budget": {}, "D2_learner": {}, "D3_rule": {}}
    for c, (rules, by) in load(src).items():
        R = {n: [r for r in rules[n] if r["set"] == st] for n in STRONG}
        s = {(m, e, n): s_vec(mean_policy(seeds_at(ck, e, st)), R[n]) for m, ck in by.items() for e in (2400, 24000) for n in STRONG}
        assert all(len(v) == 64 for v in s.values())
        net = lambda m, e, n: int(s[m, e, n].sum())  # noqa: E731
        for m in by:
            for n in STRONG:
                fam["D1_budget"][f"{c}|{m}|{n}"] = dict(effect(s[m, 24000, n] - s[m, 2400, n], rng), net=[net(m, 2400, n), net(m, 24000, n)])
            for a, b in combinations(STRONG, 2):
                fam["D3_rule"][f"{c}|{m}|{a}-{b}"] = dict(effect(s[m, 24000, a] - s[m, 24000, b], rng), net=[net(m, 24000, a), net(m, 24000, b)])
        for m in [m for m in by if m != "grpo"]:
            for n in STRONG:
                fam["D2_learner"][f"{c}|{m}-grpo|{n}"] = dict(effect(s[m, 24000, n] - s["grpo", 24000, n], rng), net=[net("grpo", 24000, n), net(m, 24000, n)])
    for cells in fam.values():
        for x, p in zip(cells.values(), holm([x["p"] for x in cells.values()])):
            x["p_holm"] = p; x["met"] = bool(p < 0.05 and abs(x["effect"]) >= MIN_EFFECT)
            # 뒤집힘 = 두 설정의 순승 부호가 반대. 크기만 변한 칸과 구별한다
            x["sign_flip"] = bool(x["net"][0] * x["net"][1] < 0)
    return fam


def resample(src, methods, sets, ep=24000):
    rng = np.random.default_rng(0); out = {}
    for c, (rules, by) in load(src).items():
        for m in methods:
            for st in sets:
                per = seeds_at(by[m], ep, st)
                for n in STRONG:
                    R = [r for r in rules[n] if r["set"] == st]; row = {}
                    for k in ("overstow", "unplaced"):
                        D = np.array([[x[k] - y[k] for x, y in zip(p, R)] for p in per])   # 시드 × 인스턴스
                        S, I = D.shape
                        bs = [D[np.ix_(rng.integers(0, S, S), rng.integers(0, I, I))].mean() for _ in range(CI_DRAWS)]
                        row[k] = dict(mean_diff=float(D.mean()), ci95=np.percentile(bs, [2.5, 97.5]).tolist())
                    row["seed_wins"] = [[int((s_vec(p, R) > 0).sum()), int((s_vec(p, R) < 0).sum())] for p in per]
                    row["seeds_ahead"] = sum(w > l for w, l in row["seed_wins"])
                    out[f"{src}|{c}|{st}|{m}|{n}"] = row
    return out


def selftest():
    from itertools import product
    for d in ([2, -1, 0, 1, 2], [1, 1, 1, 1, 1, 1], [0, 0], [-2, 1, 1]):
        brute = np.mean([abs(np.dot(sg, np.abs(d))) >= abs(sum(d)) for sg in product((-1, 1), repeat=len(d))])
        assert abs(exact_p(d) - brute) < 1e-12, (d, exact_p(d), brute)
    # 64쌍 부호 검정의 41:23(효과 18/64)이 유의한 최소 격차라는 등록 근거
    assert exact_p([1] * 41 + [-1] * 23) < 0.05 < exact_p([1] * 40 + [-1] * 24)
    a, b = dict(unplaced=0, overstow=9, lcg=0), dict(unplaced=1, overstow=0, lcg=0)
    assert s_vec([a, b, a], [b, a, a]).tolist() == [1, -1, 0]
    print("selftest ok")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "--selftest":
        selftest(); sys.exit()
    if mode == "contrasts":
        out = dict(exp021=contrasts("exp-021"), exp014_posthoc=contrasts("exp-014"))
        out["n_met"] = {k: {f: sum(x["met"] for x in c.values()) for f, c in v.items()} for k, v in out.items()}
    elif mode == "resample":
        out = {**resample("exp-014", ("ppo", "grpo", "bc_grpo"), ("heldout_VSLow2",)),
               **resample("exp-019", ("ppo", "feat_ppo", "rp_ppo"), ("seen_VSLow2", "confirm_VSHigh")),
               **resample("exp-021", ("ppo", "grpo"), ("heldout_VSLow2",))}
    else:
        sys.exit(f"모르는 모드: {mode}")
    (Path(os.environ["PWW_RESULT_DIR"]) / "metrics.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out.get("n_met", {"rows": len(out)}), indent=1))

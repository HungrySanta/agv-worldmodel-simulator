"""학회 심사 피드백(2026-11) 대응 분석 1·2: 정책 비교의 불확실성과 동률 처리 민감도.

새 학습·새 시뮬레이션 없이 저장된 정책 평가 기록(results/policy_whr_agv{2,4,6}_test/episodes.csv)만 다시 집계한다.
1. 불확실성
   - 정책 비교 일치율의 seed별 값, 평균, 표준편차, seed 5개 기준 95% 신뢰구간(t 분포, 자유도 4).
   - AGV 단위 모델 - 규칙 모델 일치율 차이의 seed별 값과 95% 신뢰구간(같은 seed끼리 짝지음).
   - 정책별 실제 성적(ego 도착 수)과 정책 쌍 차이의 95% 신뢰구간(에피소드 짝 부트스트랩, seed·에피소드 1,250개).
     차이가 0을 포함하면 그 두 정책은 실제로도 구분되지 않는다는 뜻이다.
2. 동률 처리 민감도(정책 쌍의 실제 성적이 다른 경우만 센다는 정의는 같고, World Model 쪽 동률만 다르게 처리)
   - strict(논문): World Model 동률 = 불일치
   - half: World Model 동률 = 0.5
   - exclude: World Model 동률인 쌍은 분모에서 뺌
사용: python analysis_feedback.py → results/feedback_uncertainty_ties.json, 화면 요약
"""
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np

R = Path("results")
POLICIES = ["random", "greedy", "yield", "detour"]
T95_DF4 = 2.776  # t 분포 0.975 분위수, 자유도 4
RNG = np.random.default_rng(20261123)


def load(n):
    rows = list(csv.DictReader(open(R / f"policy_whr_agv{n}_test/episodes.csv", encoding="utf-8")))
    out = {}
    for r in rows:
        key = (int(r["seed"]), r["model"])
        d = out.setdefault(key, {})
        d.setdefault(r["policy"], {})[int(r["episode"])] = r
    return out


def pairwise(d, metric, rule):
    """d: {정책: {에피소드: row}}. 반환: (일치율, 실제 차이가 있는 쌍 수, 그중 World Model 동률 수)."""
    agree = total = ties = 0.0
    eps = sorted(d[POLICIES[0]])
    for p, q in combinations(POLICIES, 2):
        for e in eps:
            dr = int(d[p][e][f"real_{metric}"]) - int(d[q][e][f"real_{metric}"])
            dw = int(d[p][e][f"wm_{metric}"]) - int(d[q][e][f"wm_{metric}"])
            if dr == 0:
                continue
            if dw == 0:
                ties += 1
                if rule == "strict":
                    total += 1
                elif rule == "half":
                    total += 1; agree += 0.5
                continue
            total += 1
            agree += np.sign(dr) == np.sign(dw)
    return (agree / total if total else float("nan")), total, ties


def ci_seeds(v):
    v = np.asarray(v, float)
    m, sd = v.mean(), v.std(ddof=1)
    h = T95_DF4 * sd / np.sqrt(len(v))
    return {"mean": m, "sd": sd, "ci95": [m - h, m + h], "per_seed": v.tolist()}


def main():
    out = {"note": "정책 6쌍, 테스트 250 에피소드 x seed 0~4. 신뢰구간은 seed 5개 기준 t 분포(자유도 4).", "configs": {}}
    for n in (2, 4, 6):
        data = load(n)
        seeds = sorted({s for s, _ in data})
        models = sorted({m for _, m in data})
        cfg = {"agreement": {}, "agent_minus_rule": {}, "ties": {}, "policy_real": {}, "policy_pairs_real": {}}
        for metric in ("ego_trips", "agv_waits"):
            for model in models:
                for rule in ("strict", "half", "exclude"):
                    vals, tot, tie = [], 0, 0
                    for s in seeds:
                        a, t, k = pairwise(data[(s, model)], metric, rule)
                        vals.append(a); tot += t; tie += k
                    cfg["agreement"][f"{metric}/{model}/{rule}"] = ci_seeds(vals)
                    if rule == "strict":
                        cfg["ties"][f"{metric}/{model}"] = {"pairs_with_real_diff": tot, "wm_ties": tie, "tie_rate": tie / tot if tot else float("nan")}
            for rule in ("strict", "half", "exclude"):
                a = cfg["agreement"][f"{metric}/agent/{rule}"]["per_seed"]
                b = cfg["agreement"][f"{metric}/freeflow/{rule}"]["per_seed"]
                diff = np.array(a) - np.array(b)
                c = ci_seeds(diff)
                c["agent_higher_seeds"] = int((diff > 0).sum())
                cfg["agent_minus_rule"][f"{metric}/{rule}"] = c
        # 정책별 실제 성적과 쌍 차이(에피소드 짝 부트스트랩). 실제 성적은 모델과 무관하므로 agent 기록에서 읽는다.
        real = {p: np.array([int(data[(s, "agent")][p][e]["real_ego_trips"]) for s in seeds for e in sorted(data[(s, "agent")][p])]) for p in POLICIES}
        wm_agent = {p: np.array([int(data[(s, "agent")][p][e]["wm_ego_trips"]) for s in seeds for e in sorted(data[(s, "agent")][p])]) for p in POLICIES}
        N = len(real[POLICIES[0]])
        idx = RNG.integers(0, N, size=(2000, N))
        for p in POLICIES:
            bs = real[p][idx].mean(1)
            cfg["policy_real"][p] = {"mean": real[p].mean(), "ci95": np.percentile(bs, [2.5, 97.5]).tolist(), "wm_agent_mean": wm_agent[p].mean()}
        for p, q in combinations(POLICIES, 2):
            d = real[p] - real[q]; bs = d[idx].mean(1)
            lo, hi = np.percentile(bs, [2.5, 97.5])
            dw = wm_agent[p] - wm_agent[q]
            cfg["policy_pairs_real"][f"{p}-{q}"] = {"diff": d.mean(), "ci95": [lo, hi], "separable": bool(lo > 0 or hi < 0), "wm_agent_diff": dw.mean()}
        out["configs"][str(n)] = cfg
    (R / "feedback_uncertainty_ties.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

    for n, cfg in out["configs"].items():
        print(f"\n=== AGV {n}대")
        for metric in ("ego_trips", "agv_waits"):
            for rule in ("strict", "half", "exclude"):
                a = cfg["agreement"][f"{metric}/agent/{rule}"]; b = cfg["agreement"][f"{metric}/freeflow/{rule}"]
                d = cfg["agent_minus_rule"][f"{metric}/{rule}"]
                print(f"  {metric:9s} {rule:7s} agent {a['mean']:.3f}±{a['sd']:.3f} [{a['ci95'][0]:.3f},{a['ci95'][1]:.3f}]  rule {b['mean']:.3f}±{b['sd']:.3f}"
                      f"  diff {d['mean']:+.3f} [{d['ci95'][0]:+.3f},{d['ci95'][1]:+.3f}] agent>rule {d['agent_higher_seeds']}/5")
            for model in ("agent", "freeflow"):
                t = cfg["ties"][f"{metric}/{model}"]
                print(f"    ties {metric} {model}: {t['wm_ties']}/{t['pairs_with_real_diff']} = {t['tie_rate']:.3f}")
        print("  실제 도착(정책별 평균 [95%CI]):", {p: f"{v['mean']:.2f} [{v['ci95'][0]:.2f},{v['ci95'][1]:.2f}]" for p, v in cfg["policy_real"].items()})
        for k, v in cfg["policy_pairs_real"].items():
            print(f"    {k:15s} 실제 차이 {v['diff']:+.3f} [{v['ci95'][0]:+.3f},{v['ci95'][1]:+.3f}] 구분{'됨' if v['separable'] else ' 안 됨'} | WM {v['wm_agent_diff']:+.3f}")


if __name__ == "__main__":
    main()

"""다단계 학습(k=5) 대 기존 1-step 학습 비교. 같은 seed(0~2), 테스트.

사용 예: python compare_multistep.py        → AGV 4대, results/multistep_compare.json
        python compare_multistep.py 6      → AGV 6대, results/multistep_compare_agv6.json
"""
import sys
import csv
import json
from pathlib import Path

import numpy as np

SEEDS = [0, 1, 2]
N = int(sys.argv[1]) if len(sys.argv) > 1 else 4
R = Path("results")


def rows(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def metrics(run, seed):
    m = {int(r["horizon"]): float(r["match_full"]) for r in rows(R / run / "metrics.csv")
         if r["model"] == "agent" and int(r["seed"]) == seed}
    c = {int(r["horizon"]): float(r["f1"]) for r in rows(R / run / "congestion.csv")
         if r["model"] == "agent" and int(r["seed"]) == seed and r["level"] == "agv_step"}
    return {"match_full": [m[h] for h in (1, 3, 5, 10)], "cong_f1_agv_step": [c[h] for h in (1, 3, 5, 10)]}


def policy(path, seed, model):
    s = json.loads((path / "summary.json").read_text(encoding="utf-8"))["by_seed"][str(seed)][model]
    pols = list(s["policy"])
    return {"pair_trips": s["ranking"]["ego_trips"]["pairwise_episode_agree"],
            "pair_waits": s["ranking"]["agv_waits"]["pairwise_episode_agree"],
            "waits_ratio": float(np.mean([s["policy"][p]["agv_waits"]["wm"] / s["policy"][p]["agv_waits"]["real"] for p in pols])),
            "best_match_trips": int(s["ranking"]["ego_trips"]["best_real"] == s["ranking"]["ego_trips"]["best_wm"])}


out = {"seeds": SEEDS, "per_seed": {}, "mean": {}}
for name, run, pol in [("onestep", f"whr_agv{N}", lambda s: R / f"policy_int_whr_agv{N}_test"),
                       ("multistep_k5", None, lambda s: R / f"policy_whrms_agv{N}_s{s}_test")]:
    per = []
    for s in SEEDS:
        d = metrics(run or f"whrms_agv{N}_s{s}", s)
        for m in ("agent", "agent_true_others", "agent_true_ego"):
            d[m] = policy(pol(s), s, m)
        per.append(d)
    out["per_seed"][name] = per
    mean = {k: np.mean([p[k] for p in per], 0).tolist() for k in ("match_full", "cong_f1_agv_step")}
    for m in ("agent", "agent_true_others", "agent_true_ego"):
        mean[m] = {k: float(np.mean([p[m][k] for p in per])) for k in per[0][m]}
    out["mean"][name] = mean
(R / ("multistep_compare.json" if N == 4 else f"multistep_compare_agv{N}.json")).write_text(json.dumps(out, indent=1), encoding="utf-8")
for name, m in out["mean"].items():
    print(name, "match_full", np.round(m["match_full"], 3), "congF1", np.round(m["cong_f1_agv_step"], 3))
    for k in ("agent", "agent_true_others", "agent_true_ego"):
        print("   ", k, {a: round(b, 3) for a, b in m[k].items()})
    for i, p in enumerate(out["per_seed"][name]):
        print("    seed", SEEDS[i], np.round(p["match_full"], 3), "pair_trips %.3f waits %.3f ratio %.2f" %
              (p["agent"]["pair_trips"], p["agent"]["pair_waits"], p["agent"]["waits_ratio"]))

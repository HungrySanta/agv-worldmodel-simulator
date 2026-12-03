"""정책 평가 결과(run_policy_eval.py)를 seed 평균±표준편차로 정리한다.

사용: python summarize_policy_eval.py --out=results/policy_whr_summary.json results/policy_whr_agv2_test results/policy_whr_agv4_test ...
"""
import json
import sys
from pathlib import Path

import numpy as np


def ms(v):
    v = np.array(v, float)
    return [float(np.nanmean(v)), float(np.nanstd(v, ddof=1)) if len(v) > 1 else 0.0]


def main(args):
    dest = Path("results/policy_summary.json")
    dirs = []
    for a in args:
        if a.startswith("--out="):
            dest = Path(a[len("--out="):])
        else:
            dirs.append(Path(a))
    out = {}
    for d in dirs:
        S = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        seeds = list(S["by_seed"])
        models = list(S["by_seed"][seeds[0]])
        R = {"run": S["run"], "split": S["split"], "seeds": len(seeds), "policies": S["policies"], "models": {}}
        for m in models:
            per = [S["by_seed"][s][m] for s in seeds if m in S["by_seed"][s]]
            M = {"ranking": {}, "policy": {}}
            for k in S["metrics"]:
                M["ranking"][k] = {
                    "pairwise_episode_agree": ms([p["ranking"][k]["pairwise_episode_agree"] for p in per]),
                    "kendall_tau_means": ms([p["ranking"][k]["kendall_tau_means"] for p in per]),
                    "best_policy_match": float(np.mean([p["ranking"][k]["best_real"] == p["ranking"][k]["best_wm"] for p in per])),
                }
            for pol in S["policies"]:
                M["policy"][pol] = {k: {f: ms([p["policy"][pol][k][f] for p in per]) for f in ("real", "wm", "bias", "mae")}
                                    for k in S["metrics"]}
                M["policy"][pol]["state_agree"] = ms([p["policy"][pol]["state_agree"] for p in per])
            R["models"][m] = M
        out[d.name] = R
    dest.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    for name, R in out.items():
        print(f"\n===== {name} ({R['seeds']} seeds)")
        pols = R["policies"]
        for m, M in R["models"].items():
            rk = M["ranking"]
            print(f"  {m:8s} 쌍 비교 일치: 도착 {rk['ego_trips']['pairwise_episode_agree'][0]:.3f}±{rk['ego_trips']['pairwise_episode_agree'][1]:.3f}"
                  f"  대기 {rk['agv_waits']['pairwise_episode_agree'][0]:.3f}±{rk['agv_waits']['pairwise_episode_agree'][1]:.3f}"
                  f"  다른 AGV 도착 {rk['agv_trips']['pairwise_episode_agree'][0]:.3f}"
                  f" | τ(도착) {rk['ego_trips']['kendall_tau_means'][0]:.2f} 최선 정책 일치(도착) {rk['ego_trips']['best_policy_match']:.1f}"
                  f" τ(대기) {rk['agv_waits']['kendall_tau_means'][0]:.2f}")
            print("           " + "  ".join(
                f"{p}: 도착 {M['policy'][p]['ego_trips']['real'][0]:.2f}/{M['policy'][p]['ego_trips']['wm'][0]:.2f}"
                f" 대기 {M['policy'][p]['agv_waits']['real'][0]:.1f}/{M['policy'][p]['agv_waits']['wm'][0]:.1f}"
                f" 상태일치 {M['policy'][p]['state_agree'][0]:.2f}" for p in pols))


if __name__ == "__main__":
    main(sys.argv[1:])

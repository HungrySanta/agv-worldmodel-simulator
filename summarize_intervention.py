"""개입 실험 요약: AGV 단위 모델, 다른 AGV를 실제 규칙으로(agent_true_others), ego를 실제 규칙으로(agent_true_ego).

사용 예: python summarize_intervention.py results/policy_int_whr_agv{2,4,6}_test --base results/policy_whr_agv{2,4,6}_test
결과: results/policy_int_whr_summary.json(첫 인자의 상위 폴더). --base를 주면 agent 결과가 기존 정책 평가와 같은지도 확인한다.
"""
import json
import sys
from pathlib import Path

import numpy as np

args = sys.argv[1:]
base = args[args.index("--base") + 1:] if "--base" in args else []
runs = args[:args.index("--base")] if "--base" in args else args
out = {}
for i, r in enumerate(runs):
    s = json.loads((Path(r) / "summary.json").read_text(encoding="utf-8"))
    res = {}
    for m in ("agent", "agent_true_others", "agent_true_ego"):
        per = [s["by_seed"][k][m] for k in s["by_seed"]]
        f = lambda g: (float(np.mean([g(p) for p in per])), float(np.std([g(p) for p in per], ddof=1)))
        res[m] = {
            "pair_trips": f(lambda p: p["ranking"]["ego_trips"]["pairwise_episode_agree"]),
            "pair_waits": f(lambda p: p["ranking"]["agv_waits"]["pairwise_episode_agree"]),
            "waits_ratio": f(lambda p: np.mean([p["policy"][q]["agv_waits"]["wm"] / p["policy"][q]["agv_waits"]["real"]
                                                for q in s["policies"]])),
            "best_match_trips": int(sum(p["ranking"]["ego_trips"]["best_real"] == p["ranking"]["ego_trips"]["best_wm"] for p in per)),
            "seeds": len(per)}
    if i < len(base):
        b = json.loads((Path(base[i]) / "summary.json").read_text(encoding="utf-8"))
        same = all(b["by_seed"][k]["agent"]["policy"] == s["by_seed"][k]["agent"]["policy"] for k in s["by_seed"])
        res["agent_matches_base"] = bool(same)
    out[Path(r).name] = res
dest = Path(runs[0]).parent / "policy_int_whr_summary.json"
dest.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
for k, v in out.items():
    print(k, "same as base:", v.get("agent_matches_base"))
    for m in ("agent", "agent_true_others", "agent_true_ego"):
        x = v[m]
        print(f"  {m:18s} trips {x['pair_trips'][0]:.3f}±{x['pair_trips'][1]:.3f}  waits {x['pair_waits'][0]:.3f}±{x['pair_waits'][1]:.3f}"
              f"  ratio {x['waits_ratio'][0]:.2f}  best {x['best_match_trips']}/{x['seeds']}")
print("saved", dest)

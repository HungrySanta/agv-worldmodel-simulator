"""창고 실험 검증: 데이터 누수, seed 0 의존성, 사건 비율, 결과 파일 일관성.

사용: python audit_warehouse.py results/wh_agv2 results/wh_agv4 results/wh_agv6
→ results/audit_warehouse.json
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from run_warehouse import load_splits
from wm.warehouse import Warehouse


def ep_hashes(ep, with_actions=True):
    out = set()
    for i in range(len(ep["dyn"])):
        b = ep["dyn"][i, 0].tobytes() + ep["static"][i].tobytes()
        if with_actions:
            b += ep["actions"][i].tobytes()
        out.add(hashlib.md5(b).hexdigest())
    return out


def main(args):
    """--out 파일을 주지 않으면 results/audit_warehouse.json(이전 규칙 본 실험)에 쓴다."""
    dest = Path("results/audit_warehouse.json")
    runs = [a for a in args if not a.startswith("--out=")]
    for a in args:
        if a.startswith("--out="):
            dest = Path(a[len("--out="):])
    report = {}
    for run in runs:
        run = Path(run)
        cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
        env = Warehouse(**cfg["env"])
        r = {"dup": {}}
        for seed in cfg["seeds"]:
            sp, _, cached = load_splits(env, cfg, seed)
            H = {k: ep_hashes(v) for k, v in sp.items()}
            I = {k: ep_hashes(v, False) for k, v in sp.items()}
            r["dup"][seed] = {"train_test_episode": len(H["train"] & H["test"]),
                              "train_valid_episode": len(H["train"] & H["valid"]),
                              "train_test_initial_state": len(I["train"] & I["test"]),
                              "test_unique": len(H["test"]), "cached": cached}
        rows = list(csv.DictReader(open(run / "metrics.csv", encoding="utf-8")))
        models = sorted({x["model"] for x in rows})
        r["seeds_1to4"] = {}
        for m in models:
            for h in (1, 10):
                v = [float(x["match_full"]) for x in rows if x["model"] == m and int(x["horizon"]) == h and x["seed"] != "0"]
                a = [float(x["match_full"]) for x in rows if x["model"] == m and int(x["horizon"]) == h]
                r["seeds_1to4"][f"{m}_h{h}"] = {"seeds1to4": round(float(np.mean(v)), 4), "all": round(float(np.mean(a)), 4)}
        onsets = json.loads((run / "error_onset.json").read_text(encoding="utf-8"))
        r["base_rate_interaction"] = float(np.mean([o["base_rate_interaction"] for o in onsets]))
        report[str(run)] = r
        print(run, json.dumps(r, ensure_ascii=False)[:600])
    dest.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])

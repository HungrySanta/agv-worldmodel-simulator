"""실행 한 번으로 데이터 생성 → 학습 → 재귀 예측 → 평가 → 결과 저장까지 수행한다.

사용 예:
  python run.py --config configs/default.json
  python run.py --config configs/default.json --set env.num_movers=1 --run-name movers1
결과는 results/<run_name>/ 에 저장된다.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from wm.data import make_splits
from wm.env import GridWorld, NUM_ACTIONS, dynamic_dim, static_dim
from wm.evaluate import event_breakdown, horizon_metrics, make_starts, rollout
from wm.models import build_model
from wm.train import train_model
from wm.viz import plot_horizon_curves, plot_trajectory

METRICS = ["mae_all", "mae_agent", "mae_movers", "match_full", "match_elem",
           "match_agent", "match_movers", "match_dirs"]


def apply_overrides(cfg, sets):
    for s in sets:
        key, val = s.split("=", 1)
        *path, last = key.split(".")
        d = cfg
        for p in path:
            d = d[p]
        d[last] = json.loads(val)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.json")
    ap.add_argument("--set", action="append", default=[], help="key.sub=JSON값")
    ap.add_argument("--run-name")
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    apply_overrides(cfg, args.set)
    if args.run_name:
        cfg["run_name"] = args.run_name
    out = Path("results") / cfg["run_name"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")

    ec, dc, ev = cfg["env"], cfg["data"], cfg["eval"]
    n, m = ec["grid_size"], ec["num_movers"]
    env = GridWorld(**ec)
    horizons, max_h = ev["horizons"], max(ev["horizons"])
    rows, timing, histories, ev_rows, onsets = [], [], {}, [], []

    for seed in cfg["seeds"]:
        np.random.seed(seed); torch.manual_seed(seed)
        t0 = time.perf_counter()
        splits = make_splits(env, dc, seed)
        t_data = time.perf_counter() - t0
        starts = make_starts(splits["test"], max_h, ev["start_stride"])
        for name in cfg["model"]["names"]:
            print(f"[seed {seed}] {name}")
            model = build_model(name, cfg["model"], dynamic_dim(m), static_dim(n), NUM_ACTIONS)
            t1 = time.perf_counter()
            model, hist = train_model(model, splits, cfg["train"], NUM_ACTIONS, seed)
            t_train = time.perf_counter() - t1
            histories[f"{name}_seed{seed}"] = hist
            if model.trainable:
                torch.save(model.state_dict(), out / f"{name}_seed{seed}.pt")
            t2 = time.perf_counter()
            pred, true = rollout(model, splits["test"], starts, max_h, NUM_ACTIONS, n, m,
                                 ev["snap_rollout"], cfg["train"]["device"])
            t_eval = time.perf_counter() - t2
            for r in horizon_metrics(pred, true, n, m):
                rows.append({"seed": seed, "model": name, **r})
            first_actions = splits["test"]["actions"][[s[0] for s in starts], [s[1] for s in starts]]
            ev_case, onset = event_breakdown(pred, true, n, m, first_actions)
            ev_rows += [{"seed": seed, "model": name, **r} for r in ev_case]
            onsets.append({"seed": seed, "model": name, **onset})
            timing.append({"seed": seed, "model": name, "data_sec": t_data, "train_sec": t_train,
                           "eval_sec": t_eval, "num_rollouts": len(starts),
                           "num_params": sum(p.numel() for p in model.parameters())})
            if seed == cfg["seeds"][0] and name != "copy":
                for i in range(3):
                    e, t = starts[i * (len(starts) // 3)]
                    plot_trajectory(pred[i * (len(starts) // 3)], true[i * (len(starts) // 3)],
                                    splits["test"]["static"][e], n, m, out / f"trajectory_{name}_{i}.png")

    with open(out / "metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["seed", "model", "horizon"] + METRICS)
        w.writeheader(); w.writerows(rows)
    with open(out / "timing.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(timing[0].keys()))
        w.writeheader(); w.writerows(timing)
    with open(out / "events.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["seed", "model", "case", "count", "acc"])
        w.writeheader(); w.writerows(ev_rows)
    (out / "error_onset.json").write_text(json.dumps(onsets, indent=1), encoding="utf-8")
    (out / "train_history.json").write_text(json.dumps(histories), encoding="utf-8")

    # seed 평균±표준편차
    summary, srows = {}, []
    for name in cfg["model"]["names"]:
        summary[name] = {}
        for key in METRICS:
            arr = np.array([[r[key] for r in rows if r["model"] == name and r["seed"] == s]
                            for s in cfg["seeds"]])  # (S, H)
            summary[name][key] = (arr.mean(0), arr.std(0, ddof=1) if len(cfg["seeds"]) > 1 else arr.std(0))
        for h in horizons:
            srows.append({"model": name, "horizon": h, **{
                f"{k}_{s}": float(summary[name][k][i][h - 1]) for k in METRICS for i, s in enumerate(("mean", "std"))}})
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(srows[0].keys()))
        w.writeheader(); w.writerows(srows)
    plot_horizon_curves(summary, out / "horizon_curves.png", horizons)

    print("\nmodel  h   MAE(all)          match_full        match_elem")
    for r in srows:
        print(f"{r['model']:5s} {r['horizon']:2d}  {r['mae_all_mean']:.4f}±{r['mae_all_std']:.4f}  "
              f"{r['match_full_mean']:.4f}±{r['match_full_std']:.4f}  {r['match_elem_mean']:.4f}±{r['match_elem_std']:.4f}")
    print(f"saved to {out}")


if __name__ == "__main__":
    main()

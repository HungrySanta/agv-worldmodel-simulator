"""다중 AGV 창고 환경: 데이터 생성 → 학습 → 재귀 예측 → 평가(정체 예측 포함) → 결과 저장.

사용 예:
  python run_warehouse.py --config configs/warehouse.json
  python run_warehouse.py --set env.num_agvs=6 --run-name wh_agv6
  python run_warehouse.py --eval-split valid --set 'seeds=[0]' --run-name tune_x   # 설정 결정은 검증 집합으로
결과는 results/<run_name>/ 에 저장된다. 생성한 데이터는 results/cache/에 저장해 다시 쓴다.
"""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from run import apply_overrides
from wm.evaluate import make_starts, rollout
from wm.models import build_model
from wm.train import train_model
from wm.viz import plot_horizon_curves
from wm.warehouse import NUM_ACTIONS, Warehouse, make_splits
from wm.wh_models import AgentWiseMLP, WarehouseMLP
from wm.wh_eval import FreeFlowBaseline, congestion_detection, event_breakdown, horizon_metrics

METRICS = ["mae_all", "mae_ego", "mae_others", "match_full", "match_elem", "match_ego", "match_others", "match_flags"]


def load_splits(env, cfg, seed):
    key = hashlib.md5(json.dumps({"env": cfg["env"], "data": cfg["data"], "seed": seed,
                                  "version": "warehouse-v1-oneway"}, sort_keys=True).encode()).hexdigest()[:12]
    path = Path("results/cache") / f"wh_{key}.npz"
    if path.exists():
        z = np.load(path)
        return {s: {k: z[f"{s}_{k}"] for k in ("dyn", "static", "actions")} for s in ("train", "valid", "test")}, 0.0, True
    t0 = time.perf_counter()
    sp = make_splits(env, cfg["data"], seed)
    dt = time.perf_counter() - t0
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{f"{s}_{k}": v for s, d in sp.items() for k, v in d.items()})
    return sp, dt, False


def make_model(name, cfg, env):
    if name == "freeflow":
        return FreeFlowBaseline(env)
    kw = {k: v for k, v in cfg["model"].items() if k != "names"}
    if name == "mlp":
        return WarehouseMLP(env.dyn_dim, env.static_dim, NUM_ACTIONS, grid_n=env.n, num_agvs=env.num_positions, **kw)
    if name == "agent":
        return AgentWiseMLP(env.dyn_dim, env.static_dim, NUM_ACTIONS, grid_n=env.n, num_agvs=env.num_positions,
                            extra_channels=env.extra_channels, **{k: v for k, v in cfg.get("agent_model", {}).items()})
    return build_model(name, kw, env.dyn_dim, env.static_dim, NUM_ACTIONS)


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/warehouse.json")
    ap.add_argument("--set", action="append", default=[], help="key.sub=JSON값")
    ap.add_argument("--run-name")
    ap.add_argument("--eval-split", default="test", choices=["test", "valid"])
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    apply_overrides(cfg, args.set)
    if args.run_name:
        cfg["run_name"] = args.run_name
    cfg["eval_split"] = args.eval_split
    out = Path("results") / cfg["run_name"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")

    env = Warehouse(**cfg["env"])
    ev = cfg["eval"]
    horizons, max_h = ev["horizons"], max(ev["horizons"])
    rows, timing, histories, ev_rows, onsets, cong_rows = [], [], {}, [], [], []
    for seed in cfg["seeds"]:
        np.random.seed(seed); torch.manual_seed(seed)
        splits, t_data, cached = load_splits(env, cfg, seed)
        es = splits[args.eval_split]
        starts = make_starts(es, max_h, ev["start_stride"])
        e_idx = np.array([s[0] for s in starts]); t_idx = np.array([s[1] for s in starts])
        acts = es["actions"][e_idx[:, None], t_idx[:, None] + np.arange(max_h)[None]]
        static = es["static"][e_idx]
        for name in cfg["model"]["names"]:
            print(f"[seed {seed}] {name}", flush=True)
            model = make_model(name, cfg, env)
            t1 = time.perf_counter()
            model, hist = train_model(model, splits, cfg["train"], NUM_ACTIONS, seed)
            t_train = time.perf_counter() - t1
            histories[f"{name}_seed{seed}"] = hist
            if model.trainable:
                torch.save(model.state_dict(), out / f"{name}_seed{seed}.pt")
            device = cfg["train"]["device"] if model.trainable else "cpu"
            t2 = time.perf_counter()
            pred, true = rollout(model.to(device) if model.trainable else model, es, starts, max_h, NUM_ACTIONS,
                                 env.n, 0, False, device)
            t_eval = time.perf_counter() - t2
            rows += [{"seed": seed, "model": name, **r} for r in horizon_metrics(env, pred, true)]
            ec, onset = event_breakdown(env, pred, true, static, acts)
            ev_rows += [{"seed": seed, "model": name, **r} for r in ec]
            onsets.append({"seed": seed, "model": name, **onset})
            cong_rows += [{"seed": seed, "model": name, **r} for r in congestion_detection(env, pred, true, horizons)]
            timing.append({"seed": seed, "model": name, "data_sec": t_data, "data_cached": cached,
                           "train_sec": t_train, "eval_sec": t_eval, "num_rollouts": len(starts),
                           "num_params": sum(p.numel() for p in model.parameters())})

    write_csv(out / "metrics.csv", rows)
    write_csv(out / "events.csv", ev_rows)
    write_csv(out / "timing.csv", timing)
    if cong_rows:
        write_csv(out / "congestion.csv", cong_rows)
    (out / "error_onset.json").write_text(json.dumps(onsets, indent=1), encoding="utf-8")
    (out / "train_history.json").write_text(json.dumps(histories), encoding="utf-8")

    summary, srows = {}, []
    for name in cfg["model"]["names"]:
        summary[name] = {}
        for key in METRICS:
            arr = np.array([[r[key] for r in rows if r["model"] == name and r["seed"] == s] for s in cfg["seeds"]])
            summary[name][key] = (arr.mean(0), arr.std(0, ddof=1) if len(cfg["seeds"]) > 1 else arr.std(0))
        for h in horizons:
            srows.append({"model": name, "horizon": h, **{
                f"{k}_{s}": float(summary[name][k][i][h - 1]) for k in METRICS for i, s in enumerate(("mean", "std"))}})
    write_csv(out / "summary.csv", srows)
    plot_horizon_curves({k: {"mae_all": v["mae_all"], "match_full": v["match_full"]} for k, v in summary.items()},
                        out / "horizon_curves.png", horizons)

    print(f"\n[{args.eval_split}] model     h   MAE(all)          match_full        match_others")
    for r in srows:
        print(f"{r['model']:9s} {r['horizon']:2d}  {r['mae_all_mean']:.4f}±{r['mae_all_std']:.4f}  "
              f"{r['match_full_mean']:.4f}±{r['match_full_std']:.4f}  {r['match_others_mean']:.4f}±{r['match_others_std']:.4f}")
    if cong_rows:
        print("\ncongestion (agv_step / window): model h precision recall f1 pos_rate")
        for name in cfg["model"]["names"]:
            for lvl in ("agv_step", "window"):
                for h in horizons:
                    v = [r for r in cong_rows if r["model"] == name and r["level"] == lvl and r["horizon"] == h]
                    print(f"  {name:9s} {lvl:8s} {h:2d}  " + "  ".join(
                        f"{np.nanmean([x[k] for x in v]):.3f}" for k in ("precision", "recall", "f1", "pos_rate")))
    print(f"saved to {out}")


if __name__ == "__main__":
    main()

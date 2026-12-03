"""창고 본 실험 결과를 seed 평균±표준편차로 정리한다.

사용: python summarize_warehouse.py results/wh_agv2 results/wh_agv4 results/wh_agv6
     python summarize_warehouse.py --out=results/whr_summary.json results/whr_agv2 results/whr_agv4 results/whr_agv6
→ results/wh_summary.json, 화면 출력
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np


def ms(v):
    v = np.array(v, float)
    return [float(np.nanmean(v)), float(np.nanstd(v, ddof=1)) if len(v) > 1 else 0.0]


def main(args):
    """--out 파일을 주지 않으면 results/wh_summary.json(이전 규칙 본 실험)에 쓴다."""
    dest = Path("results/wh_summary.json")
    runs = []
    for a in args:
        if a.startswith("--out="):
            dest = Path(a[len("--out="):])
        else:
            runs.append(a)
    out = {}
    for run in runs:
        run = Path(run)
        cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
        rows = list(csv.DictReader(open(run / "metrics.csv", encoding="utf-8")))
        ev = list(csv.DictReader(open(run / "events.csv", encoding="utf-8")))
        cg = list(csv.DictReader(open(run / "congestion.csv", encoding="utf-8")))
        on = json.loads((run / "error_onset.json").read_text(encoding="utf-8"))
        tm = list(csv.DictReader(open(run / "timing.csv", encoding="utf-8")))
        hist = json.loads((run / "train_history.json").read_text(encoding="utf-8"))
        R = {"num_agvs": cfg["env"]["num_agvs"], "models": {}}
        for m in cfg["model"]["names"]:
            d = {"horizon": {}, "events": {}, "congestion": {}, "onset": {}, "timing": {}}
            for h in cfg["eval"]["horizons"]:
                sel = [x for x in rows if x["model"] == m and int(x["horizon"]) == h]
                d["horizon"][h] = {k: ms([float(x[k]) for x in sel]) for k in
                                   ("mae_all", "match_full", "match_elem", "match_ego", "match_others", "match_flags")}
            for case in sorted({x["case"] for x in ev}):
                sel = [x for x in ev if x["model"] == m and x["case"] == case]
                d["events"][case] = {"count_per_seed": float(np.mean([int(x["count"]) for x in sel])),
                                     "acc": ms([float(x["acc"]) for x in sel])}
            for lvl in ("agv_step", "window"):
                for h in cfg["eval"]["horizons"]:
                    sel = [x for x in cg if x["model"] == m and x["level"] == lvl and int(x["horizon"]) == h]
                    d["congestion"][f"{lvl}_{h}"] = {k: ms([float(x[k]) for x in sel]) for k in
                                                     ("precision", "recall", "f1", "pos_rate")}
            so = [o for o in on if o["model"] == m]
            wrong = [o["rollouts"] - o["never_wrong"] for o in so]
            d["onset"] = {
                "never_wrong_frac": ms([o["never_wrong"] / o["rollouts"] for o in so]),
                "onset_mean_step": ms([o["onset_mean_step"] for o in so]),
                "interaction_frac": ms([o["onset_interaction"] / w for o, w in zip(so, wrong)]),
                "arrive_only_frac": ms([o["onset_arrive_only"] / w for o, w in zip(so, wrong)]),
                "static_only_frac": ms([o["onset_static_only"] / w for o, w in zip(so, wrong)]),
                "none_frac": ms([o["onset_none"] / w for o, w in zip(so, wrong)]),
                "base_rate_interaction": ms([o["base_rate_interaction"] for o in so]),
                "base_rate_none": ms([o["base_rate_none"] for o in so])}
            st = [x for x in tm if x["model"] == m]
            d["timing"] = {"train_sec": ms([float(x["train_sec"]) for x in st]),
                           "eval_sec": ms([float(x["eval_sec"]) for x in st]),
                           "data_sec_uncached": ms([float(x["data_sec"]) for x in st if x["data_cached"] == "False"]),
                           "num_params": int(st[0]["num_params"])}
            hs = [v for k, v in hist.items() if k.startswith(m + "_")]
            if hs and hs[0]:
                d["best_epoch"] = [min(h, key=lambda r: r["valid_loss"])["epoch"] for h in hs]
            R["models"][m] = d
        out[run.name] = R
    dest.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    for name, R in out.items():
        print(f"\n===== {name} (AGV {R['num_agvs']}대)")
        for m, d in R["models"].items():
            hz = d["horizon"]
            print(f"  {m:8s} full 1/3/5/10: " + " ".join(f"{hz[h]['match_full'][0]:.3f}±{hz[h]['match_full'][1]:.3f}" for h in hz)
                  + f" | MAE10 {hz[10]['mae_all'][0]:.3f}")
            e = d["events"]
            print("           events: " + ", ".join(f"{k}={v['acc'][0]:.3f}±{v['acc'][1]:.3f}({v['count_per_seed']:.0f})" for k, v in e.items()))
            c = d["congestion"]
            print("           cong agv_step F1 1/3/5/10: " + " ".join(f"{c[f'agv_step_{h}']['f1'][0]:.3f}" for h in (1, 3, 5, 10))
                  + " | P/R@1 " + f"{c['agv_step_1']['precision'][0]:.3f}/{c['agv_step_1']['recall'][0]:.3f}"
                  + " | window F1 1/3/5/10: " + " ".join(f"{c[f'window_{h}']['f1'][0]:.3f}" for h in (1, 3, 5, 10))
                  + f" | pos@1 {c['agv_step_1']['pos_rate'][0]:.3f}")
            o = d["onset"]
            print(f"           onset: never_wrong {o['never_wrong_frac'][0]:.3f}, mean {o['onset_mean_step'][0]:.2f}, "
                  f"inter {o['interaction_frac'][0]:.3f} (base {o['base_rate_interaction'][0]:.3f}), none {o['none_frac'][0]:.3f} (base {o['base_rate_none'][0]:.3f})")
            t = d["timing"]
            print(f"           train {t['train_sec'][0]:.0f}s, eval {t['eval_sec'][0]:.2f}s, data {t['data_sec_uncached'][0]:.0f}s, params {t['num_params']}, best_epoch {d.get('best_epoch')}")


if __name__ == "__main__":
    main(sys.argv[1:])

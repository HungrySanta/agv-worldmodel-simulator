"""저장된 CSV를 쓰지 않고, 데이터를 seed로 처음부터 다시 만들고 저장된 모델 가중치로 다시 예측해 결과 파일과 대조한다.

대상: 실험 폴더(기본 results/wh_agv4) seed 0의 모든 모델(Copy, 규칙, 전체 상태 MLP, AGV 단위).
확인: (1) 다시 만든 데이터가 캐시와 같은가, (2) 다시 계산한 지표가 metrics.csv·events.csv·congestion.csv와 같은가.
사용: python audit_independent.py [실험 폴더]   예: python audit_independent.py results/whr_agv4
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

from run_warehouse import load_splits, make_model
from wm.evaluate import make_starts, rollout
from wm.warehouse import NUM_ACTIONS, Warehouse, make_splits
from wm.wh_eval import congestion_detection, event_breakdown, horizon_metrics

run = Path(sys.argv[1] if len(sys.argv) > 1 else "results/wh_agv4")
cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
env = Warehouse(**cfg["env"])
seed = 0

fresh = make_splits(env, cfg["data"], seed)                    # 캐시를 쓰지 않고 새로 생성
cached, _, _ = load_splits(env, cfg, seed)
same = all(np.array_equal(fresh[s][k], cached[s][k]) for s in fresh for k in fresh[s])
print("새로 만든 데이터 == 캐시:", same)

es = fresh["test"]
starts = make_starts(es, 10, 1)
e = np.array([s[0] for s in starts]); t = np.array([s[1] for s in starts])
acts = es["actions"][e[:, None], t[:, None] + np.arange(10)[None]]
static = es["static"][e]

M = [r for r in csv.DictReader(open(run / "metrics.csv", encoding="utf-8")) if r["seed"] == "0"]
E = [r for r in csv.DictReader(open(run / "events.csv", encoding="utf-8")) if r["seed"] == "0"]
C = [r for r in csv.DictReader(open(run / "congestion.csv", encoding="utf-8")) if r["seed"] == "0"]
worst = 0.0
for name in cfg["model"]["names"]:
    model = make_model(name, cfg, env)
    if model.trainable:
        model.load_state_dict(torch.load(run / f"{name}_seed{seed}.pt", map_location="cpu"))
    model.eval()
    pred, true = rollout(model, es, starts, 10, NUM_ACTIONS, env.n, 0, False, "cpu")
    hm = horizon_metrics(env, pred, true)
    ec, _ = event_breakdown(env, pred, true, static, acts)
    cc = congestion_detection(env, pred, true, cfg["eval"]["horizons"])
    d = 0.0
    for r in hm:
        s = [x for x in M if x["model"] == name and int(x["horizon"]) == r["horizon"]][0]
        d = max(d, max(abs(float(r[k]) - float(s[k])) for k in r if k != "horizon"))
    for r in ec:
        s = [x for x in E if x["model"] == name and x["case"] == r["case"]][0]
        if not np.isnan(r["acc"]):
            d = max(d, abs(r["acc"] - float(s["acc"])))
    for r in cc:
        s = [x for x in C if x["model"] == name and x["level"] == r["level"] and int(x["horizon"]) == r["horizon"]][0]
        for k in ("precision", "recall", "f1"):
            if not np.isnan(r[k]):
                d = max(d, abs(r[k] - float(s[k])))
    worst = max(worst, d)
    print(f"{name:8s} 1-step {hm[0]['match_full']:.4f} 10-step {hm[9]['match_full']:.4f}  저장 결과와 최대 차이 {d:.2e}")
print("전체 최대 차이:", f"{worst:.2e}")

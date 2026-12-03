"""학회 심사 피드백(2026-11) 대응 분석 3: 학습·평가 행동 분포 차이의 영향.

학습 데이터의 ego 행동은 균등 무작위인데, 정책 평가는 무작위·최단 경로·양보·우회 정책으로 한다.
정책마다 실제 환경에서 만든 궤적(정책 평가와 같은 초기 상태·정거장·난수, 30 step) 위에서 저장된 AGV 단위 모델을
열린 고리로(실제 상태와 실제 행동을 넣어) 평가해, 학습 분포(테스트 집합의 무작위 행동 궤적)와 비교한다.
- 전체 일치율 1·10-step, 정체 F1(AGV-step, 1-step)
- 열린 고리 대기 배율 = 1-step에서 예측한 대기 수 / 실제 대기 수
- 실제 상호작용 빈도 = (step, AGV) 중 실제 대기 비율(정책이 만드는 상태 분포가 얼마나 다른지)
새 학습 없음. 사용: python analysis_shift.py → results/feedback_shift.json
"""
import json
from pathlib import Path

import numpy as np
import torch

from run_warehouse import load_splits, make_model
from wm.evaluate import make_starts, rollout
from wm.warehouse import NUM_ACTIONS, Warehouse
from wm.wh_eval import _reasons, congestion_detection, horizon_metrics
from wm.wh_policies import POLICIES, POLICY_NAMES, EgoTask, sample_ego_stations

STATION_SEED, POLICY_SEED, HORIZON = 7000, 9000, 30   # run_policy_eval.py와 같음
R = Path("results")
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def policy_trajectories(env, init, static, stations, pol_name, pi, seed):
    pol = POLICIES[pol_name]
    B = len(init)
    dyn = np.zeros((B, HORIZON + 1, env.dyn_dim), np.float32); acts = np.zeros((B, HORIZON), np.int64)
    for b in range(B):
        s = env.decode(init[b], static[b]); task = EgoTask(*stations[b], hold_steps=env.dwell)
        rng = np.random.default_rng([POLICY_SEED, seed, b, pi])
        dyn[b, 0] = env.encode_dynamic(s)
        for t in range(HORIZON):
            a = task.act(pol, env, s, rng)
            s = env.step(s, a); task.update(s.ego)
            acts[b, t] = a; dyn[b, t + 1] = env.encode_dynamic(s)
    return {"dyn": dyn, "static": np.asarray(static, np.float32), "actions": acts}


def evaluate(env, model, ep):
    starts = make_starts(ep, 10, 1)
    pred, true = rollout(model, ep, starts, 10, NUM_ACTIONS, env.n, 0, False, DEV)
    hm = {r["horizon"]: r for r in horizon_metrics(env, pred, true)}
    cong = {(r["level"], r["horizon"]): r for r in congestion_detection(env, pred, true, [1])}
    tw = _reasons(env, true)["wait"][:, 0]; pw = _reasons(env, pred)["wait"][:, 0]
    return {"match1": hm[1]["match_full"], "match10": hm[10]["match_full"], "f1": cong[("agv_step", 1)]["f1"],
            "wait_ratio_open": pw.sum() / max(tw.sum(), 1), "true_wait_rate": tw.mean()}


def main():
    out = {}
    for n in (2, 4, 6):
        run = R / f"whr_agv{n}"
        cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
        env = Warehouse(**cfg["env"])
        res = {k: [] for k in ["train_dist"] + list(POLICY_NAMES)}
        for seed in cfg["seeds"]:
            splits, _, _ = load_splits(env, cfg, seed)
            te = splits["test"]
            model = make_model("agent", cfg, env)
            model.load_state_dict(torch.load(run / f"agent_seed{seed}.pt", map_location="cpu")); model.to(DEV).eval()
            ep = {k: te[k] for k in ("dyn", "static", "actions")}
            res["train_dist"].append(evaluate(env, model, ep))
            init, static = te["dyn"][:, 0], te["static"]
            srng = np.random.default_rng([STATION_SEED, seed])
            stations = [sample_ego_stations(env, srng, env.decode(init[b], static[b]).ego) for b in range(len(init))]
            for pi, p in enumerate(POLICY_NAMES):
                res[p].append(evaluate(env, model, policy_trajectories(env, init, static, stations, p, pi, seed)))
            print(f"AGV {n} seed {seed} done", flush=True)
        out[str(n)] = {k: {m: {"mean": float(np.mean([r[m] for r in v])), "sd": float(np.std([r[m] for r in v], ddof=1)),
                               "per_seed": [float(r[m]) for r in v]} for m in v[0]} for k, v in res.items()}
    (R / "feedback_shift.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for n, d in out.items():
        print(f"\n=== AGV {n}대 (열린 고리, 5 seed 평균)")
        for k, v in d.items():
            print(f"  {k:10s} 1-step {v['match1']['mean']:.3f}  10-step {v['match10']['mean']:.3f}  정체F1 {v['f1']['mean']:.3f}"
                  f"  대기배율(열린) {v['wait_ratio_open']['mean']:.2f}  실제 대기 비율 {v['true_wait_rate']['mean']:.3f}")


if __name__ == "__main__":
    main()

"""정책 평가 실험: ego 정책들을 실제 시뮬레이션과 World Model 안에서 실행해 성적과 정책 순위를 비교한다.

초기 상태는 본 실험과 같은 데이터 분할(seed별 캐시)의 각 에피소드 첫 상태를 쓴다. 학습 데이터와 겹치지 않는다.
ego 정거장과 정책 난수는 seed·에피소드로 정해지므로 다시 실행하면 같은 결과가 나온다.

사용 예:
  python run_policy_eval.py --run results/wh_agv4 --split valid --seeds 0          # 설계 확인은 검증 집합으로
  python run_policy_eval.py --run results/wh_agv4 --split test                     # 본 평가(5 seed)
결과: results/policy_<run 이름>_<split>/episodes.csv, summary.json
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from run_warehouse import load_splits
from wm.wh_load import exact_predictor, intervened_predictor, load_model
from wm.wh_policies import POLICY_NAMES, sample_ego_stations
from wm.wh_policy_eval import METRICS, kendall_tau, pairwise_order, run_policy

STATION_SEED = 7000   # ego 정거장 난수(데이터 생성 seed와 다른 흐름)
POLICY_SEED = 9000    # random 정책 난수


def corr(x, y):
    return float(np.corrcoef(x, y)[0, 1]) if np.std(x) > 0 and np.std(y) > 0 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="본 실험 결과 폴더(config.json, 모델 가중치)")
    ap.add_argument("--split", default="valid", choices=["valid", "test"])
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--models", nargs="*", default=["agent", "freeflow", "mlp"])
    ap.add_argument("--policies", nargs="*", default=POLICY_NAMES)
    ap.add_argument("--horizon", type=int, default=30)
    ap.add_argument("--episodes", type=int, help="앞에서부터 이만큼만(기본: 전부)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--check-exact", action="store_true", help="완벽한 모델로 실제와 같은지 함께 확인")
    ap.add_argument("--out", help="결과 폴더(기본: results/policy_<run 이름>_<split>). 기존 결과를 덮어쓰지 않으려면 지정")
    args = ap.parse_args()

    run = Path(args.run)
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    seeds = args.seeds if args.seeds is not None else cfg["seeds"]
    out = Path(args.out) if args.out else Path("results") / f"policy_{run.name}_{args.split}"
    out.mkdir(parents=True, exist_ok=True)
    models = list(args.models) + (["exact"] if args.check_exact else [])
    rows, summary = [], {"run": str(run), "split": args.split, "horizon": args.horizon, "seeds": seeds,
                         "policies": args.policies, "metrics": METRICS, "by_seed": {}}
    for seed in seeds:
        env, _, _ = load_model(run, seed, "freeflow")
        splits, _, _ = load_splits(env, cfg, seed)
        sp = splits[args.split]
        B = len(sp["dyn"]) if args.episodes is None else min(args.episodes, len(sp["dyn"]))
        init, static = sp["dyn"][:B, 0], sp["static"][:B]
        srng = np.random.default_rng([STATION_SEED, seed])
        stations = [sample_ego_stations(env, srng, env.decode(init[b], static[b]).ego) for b in range(B)]
        summary["by_seed"][seed] = {}
        for name in models:
            if name == "exact":
                predict = exact_predictor(env)
            elif name in ("agent_true_others", "agent_true_ego"):
                # 개입 실험: AGV 단위 모델의 한쪽(다른 AGV 또는 ego) 예측을 실제 규칙으로 바꾼다
                _, base, _ = load_model(run, seed, "agent", device=args.device, prefer="pt")
                predict = intervened_predictor(env, base, name.rsplit("_", 1)[1])
            else:
                try:
                    # 저장된 결과는 PyTorch 가중치로 만들었으므로 .npz(실행 파일용 사본)가 있어도 .pt를 쓴다
                    _, predict, _ = load_model(run, seed, name, device=args.device, prefer="pt")
                except FileNotFoundError:
                    print(f"[seed {seed}] {name}: 모델 없음, 건너뜀")
                    continue
            t0 = time.perf_counter()
            res = {}
            for pi, pol in enumerate(args.policies):
                rng_seeds = [[POLICY_SEED, seed, b, pi] for b in range(B)]
                real, wm, agree = run_policy(env, predict, init, static, stations, pol, args.horizon, rng_seeds)
                res[pol] = (real, wm)
                for b in range(B):
                    rows.append({"seed": seed, "model": name, "policy": pol, "episode": b,
                                 **{f"real_{k}": int(real[k][b]) for k in METRICS},
                                 **{f"wm_{k}": int(wm[k][b]) for k in METRICS},
                                 "state_agree": float(agree["state"][b]), "action_agree": float(agree["action"][b])})
            s = {"sec": time.perf_counter() - t0, "episodes": B, "policy": {}, "ranking": {}}
            for pol, (real, wm) in res.items():
                s["policy"][pol] = {k: {"real": float(real[k].mean()), "wm": float(wm[k].mean()),
                                        "bias": float((wm[k] - real[k]).mean()),
                                        "mae": float(np.abs(wm[k] - real[k]).mean()),
                                        "corr": corr(real[k], wm[k])} for k in METRICS}
                ag = [r for r in rows if r["seed"] == seed and r["model"] == name and r["policy"] == pol]
                s["policy"][pol]["state_agree"] = float(np.mean([r["state_agree"] for r in ag]))
            for k in METRICS:
                rm = [s["policy"][p][k]["real"] for p in args.policies]
                wmm = [s["policy"][p][k]["wm"] for p in args.policies]
                acc, n = pairwise_order({p: res[p][0][k] for p in args.policies}, {p: res[p][1][k] for p in args.policies})
                s["ranking"][k] = {"kendall_tau_means": kendall_tau(rm, wmm),
                                   "best_real": args.policies[int(np.argmax(rm))],
                                   "best_wm": args.policies[int(np.argmax(wmm))],
                                   "pairwise_episode_agree": acc, "pairwise_pairs": n}
            summary["by_seed"][seed][name] = s
            print(f"[seed {seed}] {name:8s} ({s['sec']:.1f}s)  " + "  ".join(
                f"{p}: trips {s['policy'][p]['ego_trips']['real']:.2f}/{s['policy'][p]['ego_trips']['wm']:.2f}"
                f" waits {s['policy'][p]['agv_waits']['real']:.1f}/{s['policy'][p]['agv_waits']['wm']:.1f}"
                for p in args.policies)
                + f"  | tau(trips) {s['ranking']['ego_trips']['kendall_tau_means']:.2f}"
                  f" pair(trips) {s['ranking']['ego_trips']['pairwise_episode_agree']:.3f}"
                  f" pair(waits) {s['ranking']['agv_waits']['pairwise_episode_agree']:.3f}", flush=True)

    with open(out / "episodes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"saved to {out}")


if __name__ == "__main__":
    main()

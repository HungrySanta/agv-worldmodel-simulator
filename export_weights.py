"""학습된 MLP(.pt)를 실행 프로그램용 .npz로 내보내고, NumPy 예측이 PyTorch 예측과 같은지 확인한다.

사용: python export_weights.py --run results/wh_agv4 --model-seed 0
→ results/wh_agv4/mlp_seed0.npz
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from wm.wh_models import AgentWiseMLP, WarehouseMLP
from wm.np_model import load_numpy_model
from wm.warehouse import NUM_ACTIONS, Warehouse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--model-seed", type=int, default=0)
    ap.add_argument("--model", default="agent", choices=["agent", "mlp"])
    args = ap.parse_args()
    run = Path(args.run)
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    env = Warehouse(**cfg["env"])
    if args.model == "agent":
        m = AgentWiseMLP(env.dyn_dim, env.static_dim, NUM_ACTIONS, grid_n=env.n, num_agvs=env.num_positions,
                         extra_channels=env.extra_channels, **cfg.get("agent_model", {}))
    else:
        kw = {k: v for k, v in cfg["model"].items() if k != "names"}
        m = WarehouseMLP(env.dyn_dim, env.static_dim, NUM_ACTIONS, grid_n=env.n, num_agvs=env.num_positions, **kw)
    m.load_state_dict(torch.load(run / f"{args.model}_seed{args.model_seed}.pt", map_location="cpu")); m.eval()
    linears = [l for l in m.net if isinstance(l, torch.nn.Linear)]
    arrays = {}
    for i, l in enumerate(linears):
        arrays[f"w{i}"] = l.weight.detach().numpy(); arrays[f"b{i}"] = l.bias.detach().numpy()
    if args.model == "agent":
        meta = {"kind": "agent", "clamp_output": m.clamp_output, "grid_n": m.n, "num_agvs": m.P,
                "extra_channels": [list(c) for c in m.extra]}
    else:
        meta = {"kind": "mlp", "predict_delta": m.predict_delta, "grid_features": m.grid_features,
                "goal_features": m.goal_features, "clamp_output": m.clamp_output, "grid_n": m.n, "num_agvs": m.P}
    out = run / f"{args.model}_seed{args.model_seed}.npz"
    np.savez(out, meta=np.array(json.dumps(meta)), **arrays)

    # 검증: 무작위 상태 2,000개와 연속값(재귀 예측 중 나오는 값)에서 두 구현의 출력 차이
    rng = np.random.default_rng(0)
    dyn, st = [], []
    for _ in range(2000):
        s = env.reset(rng)
        dyn.append(env.encode_dynamic(s)); st.append(env.encode_static(s))
    dyn = np.stack(dyn) + rng.normal(0, 0.02, size=(2000, env.dyn_dim)).astype(np.float32)
    st = np.stack(st)
    act = np.eye(NUM_ACTIONS, dtype=np.float32)[rng.integers(0, NUM_ACTIONS, 2000)]
    with torch.no_grad():
        ref = m(torch.as_tensor(dyn), torch.as_tensor(st), torch.as_tensor(act)).numpy()
    got = load_numpy_model(out)(dyn, st, act)
    print(f"saved {out}  max |numpy - torch| = {np.abs(got - ref).max():.2e}")


if __name__ == "__main__":
    main()

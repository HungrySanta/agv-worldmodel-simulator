"""저장된 창고 World Model을 예측 함수로 읽는다(화면, 정책 평가, 실행 파일이 함께 쓴다).

예측 함수 모양: predict(dyn (B, D), static (B, S), action one-hot (B, A)) → 다음 dyn (B, D), NumPy 배열.
"""
import json
from pathlib import Path

import numpy as np

from .warehouse import NUM_ACTIONS, Warehouse


def load_model(run_dir, model_seed=0, kind=None, device="cpu", prefer="npz"):
    """학습된 World Model을 읽는다. .npz(실행 프로그램용)가 있으면 NumPy로, 없으면 PyTorch로.
    kind: "agent"(AGV 단위 모델), "mlp"(전체 상태 MLP), "freeflow"(상호작용 무시 규칙 모델).
    주지 않으면 agent를 먼저 찾는다. 반환: (env, predict, 모델 파일 경로 또는 이름).
    prefer="pt"면 .npz가 있어도 PyTorch 가중치(.pt)를 읽는다. 학습·평가 결과를 재현할 때 쓴다
    (.npz는 실행 파일용 NumPy 사본이라 출력이 약 1e-6 다르고, 닫힌 고리 정책 평가에서는 이 차이로 행동이 바뀔 수 있다)."""
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    env = Warehouse(**cfg["env"])
    if kind == "freeflow":
        return env, freeflow_predictor(env), "freeflow"
    for k in ([kind] if kind else ["agent", "mlp"]):
        npz = run_dir / f"{k}_seed{model_seed}.npz"
        if npz.exists() and not (prefer == "pt" and (run_dir / f"{k}_seed{model_seed}.pt").exists()):
            from .np_model import load_numpy_model
            return env, load_numpy_model(npz), npz
        ckpt = run_dir / f"{k}_seed{model_seed}.pt"
        if ckpt.exists():
            break
    else:
        raise FileNotFoundError(f"{run_dir}에 학습된 모델이 없습니다")
    import torch
    from .wh_models import AgentWiseMLP, WarehouseMLP
    if k == "agent":
        m = AgentWiseMLP(env.dyn_dim, env.static_dim, NUM_ACTIONS, grid_n=env.n, num_agvs=env.num_positions,
                         extra_channels=env.extra_channels, **cfg.get("agent_model", {}))
    else:
        kw = {a: b for a, b in cfg["model"].items() if a != "names"}
        m = WarehouseMLP(env.dyn_dim, env.static_dim, NUM_ACTIONS, grid_n=env.n, num_agvs=env.num_positions, **kw)
    m.load_state_dict(torch.load(ckpt, map_location="cpu"))
    m.to(device).eval()

    def predict(dyn, static, action):
        with torch.no_grad():
            t = lambda x: torch.as_tensor(np.asarray(x, np.float32), device=device)
            return m(t(dyn), t(static), t(action)).cpu().numpy()
    return env, predict, ckpt


def freeflow_predictor(env):
    """상호작용 무시 규칙 모델(wm.wh_eval.FreeFlowBaseline과 같은 계산)을 NumPy 예측 함수로."""
    def predict(dyn, static, action):
        a = np.asarray(action).argmax(-1)
        return np.stack([env.encode_dynamic(env.step(env.decode(dyn[i], static[i]), int(a[i]), interactions=False))
                         for i in range(len(dyn))])
    return predict


def exact_predictor(env):
    """실제 환경 규칙 그대로의 '완벽한 모델'(검증용: 정책 평가가 실제와 똑같이 나와야 한다)."""
    def predict(dyn, static, action):
        a = np.asarray(action).argmax(-1)
        return np.stack([env.encode_dynamic(env.step(env.decode(dyn[i], static[i]), int(a[i])))
                         for i in range(len(dyn))])
    return predict


def ego_columns(env):
    """동적 벡터에서 ego AGV에 속한 열(좌표 2개와 ego의 추가 상태). 나머지는 다른 AGV의 열이다."""
    cols = [0, 1] + [off for _, off, with_ego in env.extra_channels if with_ego]
    mask = np.zeros(env.dyn_dim, bool)
    mask[cols] = True
    return mask


def intervened_predictor(env, predict, true_part):
    """개입 실험용 예측 함수. 학습된 모델로 다음 상태를 예측한 뒤 한쪽 열만 실제 규칙의 다음 상태로 바꾼다.
    true_part="others": 다른 AGV는 실제 규칙(ego만 모델), "ego": ego만 실제 규칙(다른 AGV는 모델).
    실제 규칙은 현재 (예측) 상태에서 한 step을 계산한다."""
    exact = exact_predictor(env)
    ego = ego_columns(env)
    take = ~ego if true_part == "others" else ego

    def predict_i(dyn, static, action):
        out = np.array(predict(dyn, static, action), copy=True)
        out[:, take] = exact(dyn, static, action)[:, take]
        return out
    return predict_i

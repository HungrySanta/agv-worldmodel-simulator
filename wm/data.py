"""(State_t, Action_t, State_t+1) 전이 데이터 생성. 에피소드 단위로 train/valid/test를 나눈다."""
import numpy as np

from .env import GridWorld, NUM_ACTIONS, encode_dynamic, encode_static


def generate_episodes(env: GridWorld, num_episodes, length, rng):
    """행동은 균등 무작위. 반환: dyn (E, L+1, D), static (E, S), actions (E, L)."""
    dyn, static, actions = [], [], []
    for _ in range(num_episodes):
        s = env.reset(rng)
        acts = rng.integers(0, NUM_ACTIONS, size=length)
        traj = [encode_dynamic(s, env.n)]
        for a in acts:
            s = env.step(s, int(a))
            traj.append(encode_dynamic(s, env.n))
        dyn.append(np.stack(traj))
        static.append(encode_static(s, env.n))
        actions.append(acts)
    return {"dyn": np.stack(dyn), "static": np.stack(static), "actions": np.stack(actions)}


def make_splits(env, cfg_data, seed):
    """seed마다 독립된 rng로 세 집합을 만든다. 에피소드가 집합 사이에 섞이지 않는다."""
    rng = np.random.default_rng(seed)
    L = cfg_data["episode_length"]
    return {split: generate_episodes(env, cfg_data[f"{split}_episodes"], L, rng)
            for split in ("train", "valid", "test")}


def to_transitions(ep):
    """에피소드 → 1-step 전이 배열 (x_dyn, static, action, y_dyn)."""
    E, L1, D = ep["dyn"].shape
    L = L1 - 1
    x = ep["dyn"][:, :-1].reshape(-1, D)
    y = ep["dyn"][:, 1:].reshape(-1, D)
    st = np.repeat(ep["static"], L, axis=0)
    a = ep["actions"].reshape(-1)
    return x, st, a, y

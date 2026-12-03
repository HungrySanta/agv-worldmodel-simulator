"""PyTorch 없이 학습된 창고 MLP World Model(wm.wh_models.WarehouseMLP)로 예측한다(실행 프로그램용).

export_weights.py가 만든 .npz(가중치 + 설정)를 읽어 WarehouseMLP.forward와 같은 계산을 NumPy로 한다.
"""
import json

import numpy as np


def soft_grid(coords, n):
    """wm.models.soft_grid와 같은 계산. coords (..., 2) 정규화 좌표 → (..., n*n)."""
    cells = np.arange(n, dtype=np.float32)
    p = coords * (n - 1)
    wr = np.clip(1 - np.abs(p[..., 0:1] - cells), 0, None)
    wc = np.clip(1 - np.abs(p[..., 1:2] - cells), 0, None)
    return (wr[..., :, None] * wc[..., None, :]).reshape(*coords.shape[:-1], n * n)


class NumpyMLP:
    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        self.layers = []
        i = 0
        while f"w{i}" in z:
            self.layers.append((z[f"w{i}"].astype(np.float32), z[f"b{i}"].astype(np.float32)))
            i += 1
        self.predict_delta = meta["predict_delta"]
        self.grid_features = meta["grid_features"]
        self.goal_features = meta["goal_features"]
        self.clamp_output = meta["clamp_output"]
        self.n = meta["grid_n"]
        self.P = meta["num_agvs"]
        self.K = self.P - 1

    def __call__(self, dyn, static, action):
        """dyn (B, D), static (B, S), action one-hot (B, A) → 다음 dyn (B, D)."""
        dyn = np.asarray(dyn, np.float32); static = np.asarray(static, np.float32)
        b = dyn.shape[:-1]
        feats = [dyn, static, np.asarray(action, np.float32)]
        if self.grid_features:
            pos = dyn[..., :2 * self.P].reshape(*b, self.P, 2)
            feats.append(soft_grid(pos, self.n).reshape(*b, -1))
        if self.goal_features and self.K:
            nn2 = self.n * self.n
            st_a = static[..., nn2:nn2 + 2 * self.K].reshape(*b, self.K, 2)
            st_b = static[..., nn2 + 2 * self.K:nn2 + 4 * self.K].reshape(*b, self.K, 2)
            f = np.clip(dyn[..., 2 * self.P:2 * self.P + self.K], 0, 1)[..., None]
            feats.append(((1 - f) * soft_grid(st_a, self.n) + f * soft_grid(st_b, self.n)).reshape(*b, -1))
        h = np.concatenate(feats, axis=-1)
        for k, (w, bias) in enumerate(self.layers):
            h = h @ w.T + bias
            if k < len(self.layers) - 1:
                h = np.maximum(h, 0)
        out = dyn + h if self.predict_delta else h
        return np.clip(out, 0, 1) if self.clamp_output else out


class NumpyAgentMLP:
    """wm.wh_models.AgentWiseMLP와 같은 계산을 NumPy로 한다."""

    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        self.layers = []
        i = 0
        while f"w{i}" in z:
            self.layers.append((z[f"w{i}"].astype(np.float32), z[f"b{i}"].astype(np.float32)))
            i += 1
        self.clamp_output = meta["clamp_output"]
        self.n = meta["grid_n"]
        self.P = meta["num_agvs"]
        self.K = self.P - 1
        self.extra = [tuple(c) for c in meta.get("extra_channels", [])]

    def agent_extras(self, dyn):
        B, P, K = dyn.shape[0], self.P, self.K
        cols = []
        for _, off, with_ego in self.extra:
            v = dyn[:, off:off + (P if with_ego else K)]
            cols.append(v if with_ego else np.concatenate([np.zeros((B, 1), np.float32), v], 1))
        return np.stack(cols, -1)

    def features(self, dyn, static, action):
        B, P, K, n2 = dyn.shape[0], self.P, self.K, self.n * self.n
        G = soft_grid(dyn[:, :2 * P].reshape(B, P, 2), self.n)
        flags = dyn[:, 2 * P:2 * P + K]
        own_flag = np.concatenate([np.zeros((B, 1), np.float32), flags], 1)[..., None]
        if K:
            st_a = static[:, n2:n2 + 2 * K].reshape(B, K, 2)
            st_b = static[:, n2 + 2 * K:n2 + 4 * K].reshape(B, K, 2)
            f = np.clip(flags, 0, 1)[..., None]
            goal = (1 - f) * soft_grid(st_a, self.n) + f * soft_grid(st_b, self.n)
            own_goal = np.concatenate([np.zeros((B, 1, n2), np.float32), goal], 1)
        else:
            own_goal = np.zeros((B, P, n2), np.float32)
        others = G.sum(1, keepdims=True) - G
        others_goal = own_goal.sum(1, keepdims=True) - own_goal
        ego = np.broadcast_to(G[:, :1], (B, P, n2))
        act = np.broadcast_to(action[:, None, :], (B, P, action.shape[-1]))
        idx = np.broadcast_to(np.eye(P, dtype=np.float32)[None], (B, P, P))
        feats = [G, own_goal, own_flag, others, ego, others_goal, act, idx]
        if self.extra:
            E = self.agent_extras(dyn)
            feats.append(E)
            for c in range(E.shape[-1]):
                w = G * E[..., c:c + 1]
                feats.append(w.sum(1, keepdims=True) - w)
            wf = G * own_flag
            feats.append(wf.sum(1, keepdims=True) - wf)
        return np.concatenate(feats, -1)

    def __call__(self, dyn, static, action):
        dyn = np.asarray(dyn, np.float32); static = np.asarray(static, np.float32); action = np.asarray(action, np.float32)
        B, P, K = dyn.shape[0], self.P, self.K
        h = self.features(dyn, static, action)
        for k, (w, bias) in enumerate(self.layers):
            h = h @ w.T + bias
            if k < len(self.layers) - 1:
                h = np.maximum(h, 0)
        pos = dyn[:, :2 * P].reshape(B, P, 2) + h[..., :2]
        flags = dyn[:, 2 * P:2 * P + K] + h[:, 1:, 2]
        parts = [pos.reshape(B, 2 * P), flags]
        if self.extra:
            E = self.agent_extras(dyn) + h[..., 3:]
            for c, (_, _, with_ego) in enumerate(self.extra):
                parts.append(E[:, :, c] if with_ego else E[:, 1:, c])
        out = np.concatenate(parts, 1)
        return np.clip(out, 0, 1) if self.clamp_output else out


def load_numpy_model(path):
    meta = json.loads(str(np.load(path, allow_pickle=False)["meta"]))
    return NumpyAgentMLP(path) if meta.get("kind") == "agent" else NumpyMLP(path)

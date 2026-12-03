"""World Model. 모든 모델은 predict(dyn, static, action_onehot) → 다음 dyn 인터페이스를 따른다.

새 모델은 nn.Module로 같은 forward 시그니처를 구현하고 MODELS에 등록하면 설정 파일의 model.name으로 고를 수 있다.
"""
import torch
import torch.nn as nn


class CopyBaseline(nn.Module):
    """현재 상태를 그대로 다음 상태로 내놓는다. 학습하지 않는다."""
    trainable = False

    def __init__(self, dyn_dim, static_dim, num_actions, **_):
        super().__init__()

    def forward(self, dyn, static, action):
        return dyn


def soft_grid(coords, n):
    """정규화 좌표 (..., 2) → 칸 지도 (..., n*n). 정수 좌표에서는 one-hot과 같고, 그 사이는 쌍선형으로 나눈다."""
    cells = torch.arange(n, device=coords.device, dtype=coords.dtype)
    p = coords * (n - 1)
    wr = (1 - (p[..., 0:1] - cells).abs()).clamp(min=0)
    wc = (1 - (p[..., 1:2] - cells).abs()).clamp(min=0)
    return (wr.unsqueeze(-1) * wc.unsqueeze(-2)).flatten(-2)


class MLPWorldModel(nn.Module):
    trainable = True

    def __init__(self, dyn_dim, static_dim, num_actions, hidden_sizes=(256, 256), predict_delta=True,
                 grid_features=False, grid_n=None, num_positions=None, **_):
        """grid_n, num_positions를 주지 않으면 10×10 Grid World(wm.env)의 벡터 구조로 계산한다.
        다른 환경(wm.warehouse)은 격자 크기와 위치 개수(동적 벡터 앞쪽의 좌표 쌍 수)를 넘긴다."""
        super().__init__()
        self.n = grid_n or int(round((static_dim - 2) ** 0.5))
        self.num_pos = num_positions or 1 + (dyn_dim - 2) // 6
        self.grid_features = grid_features
        extra = self.num_pos * self.n * self.n if grid_features else 0
        layers, d = [], dyn_dim + static_dim + num_actions + extra
        for h in hidden_sizes:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        layers.append(nn.Linear(d, dyn_dim))
        self.net = nn.Sequential(*layers)
        self.predict_delta = predict_delta

    def forward(self, dyn, static, action):
        feats = [dyn, static, action]
        if self.grid_features:
            pos = dyn[..., :2 * self.num_pos].reshape(*dyn.shape[:-1], self.num_pos, 2)
            feats.append(soft_grid(pos, self.n).flatten(-2))
        out = self.net(torch.cat(feats, dim=-1))
        return dyn + out if self.predict_delta else out


MODELS = {"copy": CopyBaseline, "mlp": MLPWorldModel}


def build_model(name, cfg_model, dyn_dim, static_dim, num_actions):
    kw = {k: v for k, v in cfg_model.items() if k != "names"}
    return MODELS[name](dyn_dim, static_dim, num_actions, **kw)

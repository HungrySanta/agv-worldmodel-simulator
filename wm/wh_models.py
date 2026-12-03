"""창고 환경용 MLP World Model.

입력: 동적 상태(ego·다른 AGV 위치, 목표 플래그), 정적 상태(선반 마스크, 정거장), ego 행동 one-hot에 더해
  - grid_features: 각 AGV 위치를 n×n 칸 지도로 펼친 특징(정수 좌표에서 one-hot, 연속값은 쌍선형 분배)
  - goal_features: 다른 AGV마다 현재 목표 칸의 칸 지도(플래그로 정거장 A, B를 섞음: (1-f)·A + f·B)
출력: 현재 동적 상태에 더할 변화량. clamp_output이면 예측(평가) 때 결과를 [0, 1]로 자른다(위치·플래그는 이 범위 안에 있다).
"""
import torch
import torch.nn as nn

from .models import soft_grid


class WarehouseMLP(nn.Module):
    trainable = True

    def __init__(self, dyn_dim, static_dim, num_actions, grid_n, num_agvs, hidden_sizes=(256, 256),
                 predict_delta=True, grid_features=True, goal_features=False, clamp_output=False, **_):
        super().__init__()
        self.n, self.P, self.K = grid_n, num_agvs, num_agvs - 1
        self.grid_features, self.goal_features = grid_features, goal_features
        self.predict_delta, self.clamp_output = predict_delta, clamp_output
        nn2 = grid_n * grid_n
        extra = (self.P * nn2 if grid_features else 0) + (self.K * nn2 if goal_features else 0)
        layers, d = [], dyn_dim + static_dim + num_actions + extra
        for h in hidden_sizes:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        layers.append(nn.Linear(d, dyn_dim))
        self.net = nn.Sequential(*layers)

    def features(self, dyn, static, action):
        feats = [dyn, static, action]
        b = dyn.shape[:-1]
        if self.grid_features:
            pos = dyn[..., :2 * self.P].reshape(*b, self.P, 2)
            feats.append(soft_grid(pos, self.n).flatten(-2))
        if self.goal_features and self.K:
            nn2 = self.n * self.n
            st_a = static[..., nn2:nn2 + 2 * self.K].reshape(*b, self.K, 2)
            st_b = static[..., nn2 + 2 * self.K:nn2 + 4 * self.K].reshape(*b, self.K, 2)
            f = dyn[..., 2 * self.P:2 * self.P + self.K].clamp(0, 1).unsqueeze(-1)
            feats.append(((1 - f) * soft_grid(st_a, self.n) + f * soft_grid(st_b, self.n)).flatten(-2))
        return torch.cat(feats, dim=-1)

    def forward(self, dyn, static, action):
        out = self.net(self.features(dyn, static, action))
        out = dyn + out if self.predict_delta else out
        # 학습 중에 자르면 경계(0, 1)에 있는 값의 기울기가 사라지므로, 예측(평가) 때만 자른다.
        return out.clamp(0, 1) if (self.clamp_output and not self.training) else out


class AgentWiseMLP(nn.Module):
    """AGV 단위(객체 중심) World Model. 하나의 MLP를 모든 AGV가 공유하고, AGV마다 다음 위치 변화량과 목표 플래그 변화량을 낸다.

    AGV a의 입력: 자기 위치 칸 지도, 자기 목표 칸 지도(ego는 0), 자기 플래그, 다른 AGV 위치의 합 지도,
    ego 위치 칸 지도, 다른 AGV 목표의 합 지도, ego 행동 one-hot, AGV 번호 one-hot(우선순위).
    extra_channels(환경의 현실성 규칙: 주행 축, 남은 적재, 저속 준비)가 있으면 AGV마다 자기 추가 상태와,
    다른 AGV의 추가 상태·플래그를 위치로 펼친 합 지도를 더 받고, 추가 상태의 변화량도 낸다.
    extra_channels가 없으면 이전 구조와 같다(저장된 가중치를 그대로 읽는다).
    """
    trainable = True

    def __init__(self, dyn_dim, static_dim, num_actions, grid_n, num_agvs, hidden_sizes=(512, 512, 512),
                 clamp_output=True, extra_channels=(), **_):
        super().__init__()
        self.n, self.P, self.K = grid_n, num_agvs, num_agvs - 1
        self.clamp_output = clamp_output
        self.extra = [tuple(c) for c in extra_channels]
        X = len(self.extra)
        nn2 = grid_n * grid_n
        d = 5 * nn2 + 1 + num_actions + num_agvs + (X + X * nn2 + nn2 if X else 0)
        layers = []
        for h in hidden_sizes:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        layers.append(nn.Linear(d, 3 + X))
        self.net = nn.Sequential(*layers)

    def agent_extras(self, dyn):
        """(B, D) → (B, P, X) AGV별 추가 상태(ego에 없는 채널은 0)."""
        B, P, K = dyn.shape[0], self.P, self.K
        cols = []
        for _, off, with_ego in self.extra:
            v = dyn[:, off:off + (P if with_ego else K)]
            cols.append(v if with_ego else torch.cat([torch.zeros(B, 1, device=dyn.device), v], 1))
        return torch.stack(cols, -1)

    def features(self, dyn, static, action):
        B, P, K, n2 = dyn.shape[0], self.P, self.K, self.n * self.n
        pos = dyn[:, :2 * P].reshape(B, P, 2)
        G = soft_grid(pos, self.n)                                            # (B, P, n2)
        flags = dyn[:, 2 * P:2 * P + K]
        own_flag = torch.cat([torch.zeros(B, 1, device=dyn.device), flags], 1).unsqueeze(-1)
        if K:
            st_a = static[:, n2:n2 + 2 * K].reshape(B, K, 2)
            st_b = static[:, n2 + 2 * K:n2 + 4 * K].reshape(B, K, 2)
            f = flags.clamp(0, 1).unsqueeze(-1)
            goal = (1 - f) * soft_grid(st_a, self.n) + f * soft_grid(st_b, self.n)   # (B, K, n2)
            own_goal = torch.cat([torch.zeros(B, 1, n2, device=dyn.device), goal], 1)
        else:
            own_goal = torch.zeros(B, P, n2, device=dyn.device)
        others = G.sum(1, keepdim=True) - G
        others_goal = own_goal.sum(1, keepdim=True) - own_goal
        ego = G[:, :1].expand(B, P, n2)
        act = action.unsqueeze(1).expand(B, P, action.shape[-1])
        idx = torch.eye(P, device=dyn.device).unsqueeze(0).expand(B, P, P)
        feats = [G, own_goal, own_flag, others, ego, others_goal, act, idx]
        if self.extra:
            E = self.agent_extras(dyn)                                        # (B, P, X)
            feats.append(E)
            for c in range(E.shape[-1]):                                      # 다른 AGV의 추가 상태 지도
                w = G * E[..., c:c + 1]
                feats.append(w.sum(1, keepdim=True) - w)
            wf = G * own_flag                                                 # 다른 AGV의 플래그(짐) 지도
            feats.append(wf.sum(1, keepdim=True) - wf)
        return torch.cat(feats, -1)

    def forward(self, dyn, static, action):
        B, P, K = dyn.shape[0], self.P, self.K
        out = self.net(self.features(dyn, static, action))                    # (B, P, 3 + X)
        pos = dyn[:, :2 * P].reshape(B, P, 2) + out[..., :2]
        flags = dyn[:, 2 * P:2 * P + K] + out[:, 1:, 2]
        parts = [pos.reshape(B, 2 * P), flags]
        if self.extra:
            E = self.agent_extras(dyn) + out[..., 3:]
            for c, (_, _, with_ego) in enumerate(self.extra):
                parts.append(E[:, :, c] if with_ego else E[:, 1:, c])
        res = torch.cat(parts, 1)
        return res.clamp(0, 1) if (self.clamp_output and not self.training) else res

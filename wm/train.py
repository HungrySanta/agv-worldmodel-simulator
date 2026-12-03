"""1-step 지도 학습. 검증 손실이 가장 낮은 에폭의 가중치를 쓴다.

cfg_train["rollout_k"] > 1이면 다단계(rollout) 학습을 한다. 에피소드를 길이 k의 겹치지 않는 구간으로 나누고,
구간 첫 실제 상태에서 자기 예측을 다시 넣어 k step을 굴린 뒤 k개 예측의 MSE 평균을 손실로 쓴다.
다시 넣는 상태는 평가 때처럼 [0, 1]로 자른다. 한 에폭에 모든 전이가 한 번씩 정답으로 쓰이는 것은 1-step 학습과 같다.
"""
import copy

import numpy as np
import torch
import torch.nn.functional as F

from .data import to_transitions


def _tensors(ep, num_actions, device):
    x, st, a, y = to_transitions(ep)
    t = lambda v: torch.as_tensor(v, dtype=torch.float32, device=device)
    return t(x), t(st), F.one_hot(torch.as_tensor(a, device=device).long(), num_actions).float(), t(y)


def _windows(ep, k, num_actions, device):
    """길이 k 구간: states (W, k+1, D), static (W, S), actions (W, k, A)."""
    E, L1, D = ep["dyn"].shape
    L = L1 - 1
    assert L % k == 0, f"episode length {L} must be divisible by rollout_k {k}"
    n = L // k
    s = ep["dyn"][:, :L].reshape(E, n, k, D)
    last = ep["dyn"][:, k::k][:, :, None]                                   # 각 구간의 마지막 상태
    states = np.concatenate([s, last], 2).reshape(E * n, k + 1, D)
    acts = ep["actions"].reshape(E * n, k)
    st = np.repeat(ep["static"], n, axis=0)
    t = lambda v: torch.as_tensor(v, dtype=torch.float32, device=device)
    return t(states), t(st), F.one_hot(torch.as_tensor(acts, device=device).long(), num_actions).float()


def _rollout_loss(model, states, static, acts):
    cur, loss = states[:, 0], 0.0
    k = acts.shape[1]
    for j in range(k):
        pred = model(cur, static, acts[:, j])
        loss = loss + F.mse_loss(pred, states[:, j + 1])
        cur = pred.clamp(0, 1)
    return loss / k


def train_model(model, splits, cfg_train, num_actions, seed, log=print):
    device = cfg_train["device"]
    model.to(device)
    if not model.trainable:
        return model, []
    torch.manual_seed(seed)
    k = cfg_train.get("rollout_k", 1)
    if k > 1:
        return _train_rollout(model, splits, cfg_train, num_actions, seed, k, log)
    tr = _tensors(splits["train"], num_actions, device)
    va = _tensors(splits["valid"], num_actions, device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg_train["lr"])
    gen = torch.Generator(device="cpu").manual_seed(seed)
    n, bs = tr[0].shape[0], cfg_train["batch_size"]
    best, best_state, history = float("inf"), None, []
    for epoch in range(cfg_train["epochs"]):
        model.train()
        perm = torch.randperm(n, generator=gen)
        total = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs].to(device)
            loss = F.mse_loss(model(tr[0][idx], tr[1][idx], tr[2][idx]), tr[3][idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            vloss = F.mse_loss(model(va[0], va[1], va[2]), va[3]).item()
        history.append({"epoch": epoch + 1, "train_loss": total / n, "valid_loss": vloss})
        if vloss < best:
            best, best_state = vloss, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    log(f"  best valid loss {best:.6f}")
    return model, history


def _train_rollout(model, splits, cfg_train, num_actions, seed, k, log):
    """다단계 학습. 배치 크기는 구간 수 기준으로 batch_size // k라서 한 번의 갱신에 쓰는 전이 수가 1-step 학습과 같다.
    검증 손실도 같은 k-step rollout 손실이고, 이 손실이 가장 낮은 에폭의 가중치를 쓴다(검증은 학습 모드 출력, 자르기 없음)."""
    device = cfg_train["device"]
    tr = _windows(splits["train"], k, num_actions, device)
    va = _windows(splits["valid"], k, num_actions, device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg_train["lr"])
    gen = torch.Generator(device="cpu").manual_seed(seed)
    n, bs = tr[0].shape[0], max(1, cfg_train["batch_size"] // k)
    best, best_state, history = float("inf"), None, []
    for epoch in range(cfg_train["epochs"]):
        model.train()
        perm = torch.randperm(n, generator=gen)
        total = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs].to(device)
            loss = _rollout_loss(model, tr[0][idx], tr[1][idx], tr[2][idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        with torch.no_grad():
            vloss = _rollout_loss(model, *va).item()
        history.append({"epoch": epoch + 1, "train_loss": total / n, "valid_loss": vloss})
        if vloss < best:
            best, best_state = vloss, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    model.eval()
    log(f"  best valid rollout loss (k={k}) {best:.6f}")
    return model, history

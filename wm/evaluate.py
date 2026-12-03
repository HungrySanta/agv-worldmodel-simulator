"""재귀 다단계 예측과 Horizon별 오차 계산.

테스트 에피소드의 각 시작 시점 t에서, 실제 s_t와 실제 행동 a_t..a_(t+H-1)을 주고
ŝ_(t+k+1) = f(ŝ_(t+k), a_(t+k)), ŝ_t = s_t 로 예측한다. 정적 요소(목표, 장애물)는 실제 값을 쓴다.
"""
import numpy as np
import torch
import torch.nn.functional as F


def make_starts(ep, max_h, stride):
    E, L1, _ = ep["dyn"].shape
    L = L1 - 1
    return [(e, t) for e in range(E) for t in range(0, L - max_h + 1, stride)]


def snap(dyn, n, m):
    """예측 상태를 가장 가까운 유효 상태로 맞춘다(좌표 반올림·클리핑, 방향 one-hot)."""
    scale = n - 1
    pos = (dyn[:, :2 + 2 * m] * scale).round().clamp(0, scale) / scale
    dirs = F.one_hot(dyn[:, 2 + 2 * m:].reshape(-1, m, 4).argmax(-1), 4).float().reshape(-1, 4 * m)
    return torch.cat([pos, dirs], dim=1)


@torch.no_grad()
def rollout(model, ep, starts, max_h, num_actions, n, m, snap_rollout=False, device="cpu"):
    """반환: pred, true (B, max_h+1, D). index 0은 시작 상태."""
    model.eval()
    e = np.array([s[0] for s in starts]); t = np.array([s[1] for s in starts])
    steps = t[:, None] + np.arange(max_h + 1)[None]
    true = torch.as_tensor(ep["dyn"][e[:, None], steps], device=device)
    static = torch.as_tensor(ep["static"][e], device=device)
    acts = torch.as_tensor(ep["actions"][e[:, None], steps[:, :-1]], device=device).long()
    cur = true[:, 0]
    preds = [cur]
    for k in range(max_h):
        cur = model(cur, static, F.one_hot(acts[:, k], num_actions).float())
        if snap_rollout:
            cur = snap(cur, n, m)
        preds.append(cur)
    return torch.stack(preds, 1).cpu().numpy(), true.cpu().numpy()


def horizon_metrics(pred, true, n, m):
    """k=1..H 각각의 지표. 좌표는 칸 단위."""
    scale = n - 1
    P = 2 + 2 * m
    pos_p = pred[:, :, :P].reshape(*pred.shape[:2], 1 + m, 2) * scale
    pos_t = true[:, :, :P].reshape(*true.shape[:2], 1 + m, 2) * scale
    dir_p = pred[:, :, P:].reshape(*pred.shape[:2], m, 4).argmax(-1)
    dir_t = true[:, :, P:].reshape(*true.shape[:2], m, 4).argmax(-1)
    abs_err = np.abs(pos_p - pos_t)                                  # (B, H+1, 1+m, 2)
    pos_ok = (np.clip(np.round(pos_p), 0, scale) == np.round(pos_t)).all(-1)  # (B, H+1, 1+m)
    dir_ok = (dir_p == dir_t)                                          # (B, H+1, m)
    rows = []
    for k in range(1, pred.shape[1]):
        rows.append({
            "horizon": k,
            "mae_all": abs_err[:, k].mean(),
            "mae_agent": abs_err[:, k, 0].mean(),
            "mae_movers": abs_err[:, k, 1:].mean(),
            "match_full": (pos_ok[:, k].all(-1) & dir_ok[:, k].all(-1)).mean(),
            "match_elem": pos_ok[:, k].mean(),
            "match_agent": pos_ok[:, k, 0].mean(),
            "match_movers": pos_ok[:, k, 1:].mean(),
            "match_dirs": dir_ok[:, k].mean(),
        })
    return rows


def _events(true, m):
    """실제 전이 k-1→k의 사건: agent가 제자리인지(정지·충돌), 각 mover가 튕겼는지. (B, H)"""
    P = 2 + 2 * m
    agent_still = (np.abs(true[:, 1:, :2] - true[:, :-1, :2]).sum(-1) < 1e-6)
    d = true[:, :, P:].reshape(*true.shape[:2], m, 4).argmax(-1)
    bounce = (d[:, 1:] != d[:, :-1])  # (B, H, m)
    return agent_still, bounce


def event_breakdown(pred, true, n, m, first_actions=None):
    """1-step 예측 정확도를 사건 종류별로 나누고, 각 rollout에서 처음 틀린 step의 사건을 센다.

    first_actions(B,)를 주면 Agent 제자리를 정지 행동(4)과 막힌 이동(충돌)으로 나눈 정확도도 계산한다.
    """
    scale = n - 1
    P = 2 + 2 * m
    pos_p = np.clip(np.round(pred[:, :, :P].reshape(*pred.shape[:2], 1 + m, 2) * scale), 0, scale)
    pos_t = np.round(true[:, :, :P].reshape(*true.shape[:2], 1 + m, 2) * scale)
    pos_ok = (pos_p == pos_t).all(-1)
    dir_ok = (pred[:, :, P:].reshape(*pred.shape[:2], m, 4).argmax(-1)
              == true[:, :, P:].reshape(*true.shape[:2], m, 4).argmax(-1))
    full_ok = pos_ok.all(-1) & dir_ok.all(-1)  # (B, H+1)
    agent_still, bounce = _events(true, m)
    rows = [
        {"case": "agent_moved", "count": int((~agent_still[:, 0]).sum()), "acc": pos_ok[:, 1, 0][~agent_still[:, 0]].mean()},
        {"case": "agent_still", "count": int(agent_still[:, 0].sum()), "acc": pos_ok[:, 1, 0][agent_still[:, 0]].mean()},
        {"case": "mover_straight", "count": int((~bounce[:, 0]).sum()), "acc": pos_ok[:, 1, 1:][~bounce[:, 0]].mean()},
        {"case": "mover_bounce", "count": int(bounce[:, 0].sum()), "acc": pos_ok[:, 1, 1:][bounce[:, 0]].mean()},
    ]
    if first_actions is not None:
        stay = agent_still[:, 0] & (first_actions == 4)
        blocked = agent_still[:, 0] & (first_actions != 4)
        rows += [{"case": "agent_stay_action", "count": int(stay.sum()), "acc": pos_ok[:, 1, 0][stay].mean()},
                 {"case": "agent_blocked", "count": int(blocked.sum()), "acc": pos_ok[:, 1, 0][blocked].mean()}]
    # 처음 틀린 step k*(1..H)과 그 step의 실제 사건
    H = pred.shape[1] - 1
    wrong = ~full_ok[:, 1:]
    has = wrong.any(1)
    k = wrong.argmax(1)  # 0-based
    idx = np.nonzero(has)[0]
    b = bounce[idx, k[idx]].any(-1)
    s = agent_still[idx, k[idx]]
    onset = {"rollouts": len(pred), "never_wrong": int((~has).sum()),
             "onset_mean_step": float((k[idx] + 1).mean()) if len(idx) else float("nan"),
             "onset_bounce_only": int((b & ~s).sum()), "onset_agent_still_only": int((s & ~b).sum()),
             "onset_both": int((b & s).sum()), "onset_neither": int((~b & ~s).sum()),
             # 전체 step 중 반사도 Agent 제자리도 없는 step의 실제 비율(독립 가정 없이)
             "base_rate_neither": float((~bounce.any(-1) & ~agent_still).mean()),
             # 비교 기준: 모든 step에서 해당 사건이 일어나는 비율
             "base_rate_bounce": float(bounce.any(-1).mean()), "base_rate_agent_still": float(agent_still.mean()),
             "onset_hist": np.bincount(k[idx] + 1, minlength=H + 1)[1:].tolist()}
    return rows, onset

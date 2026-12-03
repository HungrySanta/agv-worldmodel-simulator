"""창고 환경용 기준 모델과 평가: step별 지표, 사건별 1-step 정확도, 첫 오류 지점, 정체(대기) 예측.

사건 정의(실제 전이 k-1 → k):
  ego: 이동 / 정지 행동 / 선반·벽·역주행에 막힘(정적 막힘) / 다른 AGV에 막힘
  다른 AGV: 전진(목표까지 거리 감소) / 대기(제자리) / 비킴(이동했지만 거리 감소 없음) / 도착(목표 전환)
  상호작용 사건: 다른 AGV의 대기·비킴 또는 ego의 AGV 막힘
정체 예측: 다른 AGV가 한 step 동안 제자리에 있으면(대기) 정체로 본다. 실제는 실제 궤적에서,
  예측은 반올림한 예측 위치가 직전 예측 위치와 같은지로 판정한다.
현실성 규칙(적재·회전·저속)을 켠 환경에서는 그 때문에 멈춘 것(적재·회전·출발 준비)은 대기에서 빼고 따로 센다.
  예측에서도 예측한 추가 상태(축, 남은 적재, 출발 준비)로 같은 방식으로 판정한다. 규칙을 끄면 이전 정의와 같다.
"""
import numpy as np
import torch
import torch.nn as nn

from .warehouse import ACTIONS, NUM_ACTIONS


class FreeFlowBaseline(nn.Module):
    """선반 배치·일방통행·최단 경로·목표 전환 규칙은 정확히 알지만 AGV끼리 막히는 것은 무시하는 규칙 모델."""
    trainable = False

    def __init__(self, env):
        super().__init__()
        self.env = env

    def forward(self, dyn, static, action):
        d = dyn.detach().cpu().numpy(); st = static.detach().cpu().numpy()
        a = action.detach().cpu().numpy().argmax(-1)
        out = np.stack([self.env.encode_dynamic(self.env.step(self.env.decode(d[i], st[i]), int(a[i]), interactions=False))
                        for i in range(len(d))])
        return torch.as_tensor(out, device=dyn.device)


def _int_pos(env, dyn):
    return np.clip(np.round(env.positions(dyn)), 0, env.n - 1).astype(int)


def _agent_ok(env, pred, true):
    """(B, H+1, 1+K) AGV별로 예측이 맞았는가: 위치, 목표 플래그(ego 제외), 현실성 규칙의 추가 상태(있으면)."""
    ok = (_int_pos(env, pred) == _int_pos(env, true)).all(-1)
    if env.K:
        ok[..., 1:] &= (env.flags(pred) > 0.5) == (env.flags(true) > 0.5)
    if env.extra_channels:
        ok &= (env.extras_int(pred) == env.extras_int(true)).all(-1)
    return ok


def _reasons(env, dyn):
    """궤적 (B, H+1, D)에서 다른 AGV가 각 step(k-1 → k)에 움직였는지·왜 멈췄는지. env.stop_reasons의 배열판.
    반환: dict of (B, H, K) bool — moved, turn, load, prep, wait(다른 AGV에 막혀 대기 = 정체)."""
    P = _int_pos(env, dyn)[:, :, 1:]
    moved = (P[:, 1:] != P[:, :-1]).any(-1)
    z = np.zeros_like(moved)
    turn, load, prep = z.copy(), z.copy(), z.copy()
    if env.extra_channels:
        E = env.extras_int(dyn)[:, :, 1:]                                  # (B, H+1, K, X)
        names = [c[0] for c in env.extra_channels]
        if "axis" in names:
            a = E[..., names.index("axis")]
            turn = (a[:, 1:] != a[:, :-1]) & ~moved
        if "dwell" in names:
            load = (E[:, :-1, :, names.index("dwell")] > 0) & ~moved
        if "prog" in names:
            g = E[..., names.index("prog")]
            prep = (g[:, :-1] == 0) & (g[:, 1:] == 1) & ~moved
    return {"moved": moved, "turn": turn, "load": load, "prep": prep, "wait": ~moved & ~turn & ~load & ~prep}


def horizon_metrics(env, pred, true):
    pp, tp = env.positions(pred), env.positions(true)
    ok_pos = (_int_pos(env, pred) == _int_pos(env, true)).all(-1)            # (B, H+1, 1+K)
    ok_flag = (env.flags(pred) > 0.5) == (env.flags(true) > 0.5)              # (B, H+1, K)
    ok_agent = _agent_ok(env, pred, true)
    err = np.abs(pp - tp)
    rows = []
    for k in range(1, pred.shape[1]):
        row = {
            "horizon": k,
            "mae_all": err[:, k].mean(), "mae_ego": err[:, k, 0].mean(),
            "mae_others": err[:, k, 1:].mean() if env.K else 0.0,
            "match_full": ok_agent[:, k].all(-1).mean(),
            "match_elem": ok_pos[:, k].mean(), "match_ego": ok_pos[:, k, 0].mean(),
            "match_others": ok_pos[:, k, 1:].mean() if env.K else 1.0,
            "match_flags": ok_flag[:, k].mean() if env.K else 1.0,
        }
        if env.extra_channels:
            row["match_extras"] = (env.extras_int(pred[:, k]) == env.extras_int(true[:, k])).all(-1).mean()
        rows.append(row)
    return rows


def true_events(env, true, static, actions):
    """실제 궤적의 사건. true (B, H+1, D), static (B, S), actions (B, H). 반환 dict of bool 배열."""
    B, H1, _ = true.shape
    H, K = H1 - 1, env.K
    P = _int_pos(env, true)                                   # (B, H+1, 1+K, 2)
    Fl = env.flags(true) > 0.5                                # (B, H+1, K)
    sc = env.n - 1
    nn_ = env.n * env.n
    st_a = np.clip(np.round(static[:, nn_:nn_ + 2 * K] * sc), 0, sc).astype(int).reshape(B, K, 2)
    st_b = np.clip(np.round(static[:, nn_ + 2 * K:nn_ + 4 * K] * sc), 0, sc).astype(int).reshape(B, K, 2)
    deltas = np.array(ACTIONS)[actions]                       # (B, H, 2)
    ego_moved = (P[:, 1:, 0] != P[:, :-1, 0]).any(-1)
    ego_stay = actions == 4
    ego_turn = np.zeros_like(ego_moved)
    if env.rotation:
        a = env.extras_int(true)[:, :, 0, [c[0] for c in env.extra_channels].index("axis")]
        ego_turn = (a[:, 1:] != a[:, :-1]) & ~ego_moved
    target = P[:, :-1, 0] + deltas
    hit_agv = (P[:, :-1, 1:] == target[:, :, None, :]).all(-1).any(-1) if K else np.zeros((B, H), bool)
    ego_blocked = ~ego_moved & ~ego_stay & ~ego_turn
    ev = {"ego_moved": ego_moved, "ego_stay_action": ego_stay & ~ego_moved,
          "ego_blocked_agv": ego_blocked & hit_agv, "ego_blocked_static": ego_blocked & ~hit_agv}
    if env.rotation:
        ev["ego_turn"] = ego_turn
    rs = _reasons(env, true)
    moved = rs["moved"]                                       # (B, H, K)
    closer = np.zeros((B, H, K), bool)
    for b in range(B):
        for i in range(K):
            for k in range(H):
                g = st_b[b, i] if Fl[b, k, i] else st_a[b, i]
                d = env.dist_map(g)
                p0, p1 = P[b, k, 1 + i], P[b, k + 1, 1 + i]
                closer[b, k, i] = d[p1[0], p1[1]] < d[p0[0], p0[1]]
    ev.update({"agv_forward": moved & closer, "agv_wait": rs["wait"], "agv_backoff": moved & ~closer,
               "agv_arrive": Fl[:, 1:] != Fl[:, :-1]})
    if env.rotation:
        ev["agv_turn"] = rs["turn"]
    if env.dwell:
        ev["agv_load"] = rs["load"]
    if env.slow:
        ev["agv_prep"] = rs["prep"]
    ev["interaction"] = ev["agv_wait"].any(-1) | ev["agv_backoff"].any(-1) | ev["ego_blocked_agv"]
    return ev


def event_breakdown(env, pred, true, static, actions):
    ev = true_events(env, true, static, actions)
    ok_pos = (_int_pos(env, pred) == _int_pos(env, true)).all(-1)
    ok_agent = _agent_ok(env, pred, true)
    rows = []
    ego_cases = ["ego_moved", "ego_stay_action", "ego_blocked_static", "ego_blocked_agv"] + \
        (["ego_turn"] if env.rotation else [])
    for case in ego_cases:
        m = ev[case][:, 0]
        ok = ok_agent[:, 1, 0] if env.extra_channels else ok_pos[:, 1, 0]
        rows.append({"case": case, "count": int(m.sum()), "acc": float(ok[m].mean()) if m.any() else float("nan")})
    agv_cases = ["agv_forward", "agv_wait", "agv_backoff", "agv_arrive"] + \
        [c for c in ("agv_turn", "agv_load", "agv_prep") if c in ev]
    for case in agv_cases:
        m = ev[case][:, 0]                                    # (B, K)
        ok = ok_agent[:, 1, 1:]
        rows.append({"case": case, "count": int(m.sum()), "acc": float(ok[m].mean()) if m.any() else float("nan")})
    # 첫 오류 step과 그때의 사건
    full_ok = ok_agent.all(-1)
    wrong = ~full_ok[:, 1:]
    has = wrong.any(1)
    k = wrong.argmax(1)
    idx = np.nonzero(has)[0]
    inter = ev["interaction"][idx, k[idx]]
    arrive = ev["agv_arrive"].any(-1)[idx, k[idx]]
    static_blk = ev["ego_blocked_static"][idx, k[idx]]
    none_mask = ~ev["interaction"] & ~ev["agv_arrive"].any(-1) & ~ev["ego_blocked_static"]
    onset = {"rollouts": len(pred), "never_wrong": int((~has).sum()),
             "onset_mean_step": float((k[idx] + 1).mean()) if len(idx) else float("nan"),
             "onset_interaction": int(inter.sum()), "onset_arrive_only": int((arrive & ~inter).sum()),
             "onset_static_only": int((static_blk & ~inter & ~arrive).sum()),
             "onset_none": int(none_mask[idx, k[idx]].sum()),
             "base_rate_interaction": float(ev["interaction"].mean()), "base_rate_none": float(none_mask.mean()),
             "onset_hist": np.bincount(k[idx] + 1, minlength=pred.shape[1])[1:].tolist()}
    return rows, onset


def _prf(t, p):
    tp = int((t & p).sum()); fp = int((~t & p).sum()); fn = int((t & ~p).sum())
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if tp and (prec + rec) else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": prec, "recall": rec, "f1": f1, "pos_rate": float(t.mean())}


def congestion_detection(env, pred, true, horizons):
    """정체(다른 AGV 대기) 예측. AGV 단위: (rollout, step k, AGV)마다 대기 여부. 구간 단위: k step 안에 대기가 하나라도 있는가."""
    if env.K == 0:
        return []
    t_wait = _reasons(env, true)["wait"]                                      # (B, H, K)
    p_wait = _reasons(env, pred)["wait"]
    rows = []
    for k in horizons:
        rows.append({"level": "agv_step", "horizon": k, **_prf(t_wait[:, k - 1], p_wait[:, k - 1])})
        rows.append({"level": "window", "horizon": k, **_prf(t_wait[:, :k].any((1, 2)), p_wait[:, :k].any((1, 2)))})
    return rows

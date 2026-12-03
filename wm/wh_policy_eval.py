"""World Model 안에서 정책을 실행해 얻은 성적과 실제 시뮬레이션 성적을 비교한다(정책 평가기로서의 World Model).

같은 초기 상태와 같은 ego 작업(정거장 A, B)에서 두 번 실행한다.
- 실제: 정책이 실제 상태를 보고 행동하고, 환경 규칙이 다음 상태를 정한다.
- World Model 안(닫힌 고리): 정책이 World Model이 예측한 상태(반올림)를 보고 행동하고, World Model이 다음 상태를 예측한다.
  정책의 행동이 다시 예측에 영향을 주므로, 예측이 틀리면 행동도 실제와 달라질 수 있다.

에피소드 성적(둘 다 같은 정의로 센다. 위치는 반올림한 칸 좌표):
- ego_trips   : ego가 목표 정거장에 도착한 횟수(작업 처리량)
- ego_blocked : ego가 이동 행동을 했는데 제자리인 step 수
- agv_waits   : 다른 AGV가 제자리에 있었던 (step, AGV) 수(정체)
- agv_trips   : 다른 AGV의 도착(목표 플래그 전환) 횟수
"""
import numpy as np

from .warehouse import NUM_ACTIONS
from .wh_policies import POLICIES, STAY, EgoTask

METRICS = ["ego_trips", "ego_blocked", "agv_waits", "agv_trips"]


def _view(env, dyn, static):
    return env.decode(np.asarray(dyn, np.float32), np.asarray(static, np.float32))


def count_step(env, prev, cur, action, m):
    """한 step의 성적을 m에 더한다. 회전으로 제자리인 것은 ego 막힘이 아니고, 다른 AGV의 적재·회전·출발 준비는 대기가 아니다."""
    turned = env.rotation and cur.axis[0] != prev.axis[0]
    if action != STAY and (cur.ego == prev.ego).all() and not turned:
        m["ego_blocked"] += 1
    if env.K:
        m["agv_waits"] += int(env.stop_reasons(prev, cur)["wait"].sum())
        m["agv_trips"] += int((cur.flag != prev.flag).sum())


def run_policy(env, predict, init_dyn, static, stations, policy, horizon, rng_seeds):
    """정책 하나를 에피소드 B개에서 실제와 World Model 안에서 실행한다.
    init_dyn (B, D), static (B, S), stations: [(A, B)] * B, rng_seeds: 에피소드별 정책 난수 seed.
    반환: real, wm = {지표: (B,) 배열}, agree = {"state": (B,) 같은 상태였던 step 비율, "action": 같은 행동 비율}."""
    pol = POLICIES[policy]
    B = len(init_dyn)
    real = {k: np.zeros(B, int) for k in METRICS}
    wm = {k: np.zeros(B, int) for k in METRICS}
    same_state = np.zeros(B); same_action = np.zeros(B)
    true_s = [_view(env, init_dyn[b], static[b]) for b in range(B)]
    dyn = np.asarray(init_dyn, np.float32).copy()
    task_r = [EgoTask(*stations[b], hold_steps=env.dwell) for b in range(B)]
    task_w = [t.copy() for t in task_r]
    rng_r = [np.random.default_rng(s) for s in rng_seeds]
    rng_w = [np.random.default_rng(s) for s in rng_seeds]
    for _ in range(horizon):
        views = [_view(env, dyn[b], static[b]) for b in range(B)]
        a_r = [task_r[b].act(pol, env, true_s[b], rng_r[b]) for b in range(B)]
        a_w = [task_w[b].act(pol, env, views[b], rng_w[b]) for b in range(B)]
        onehot = np.zeros((B, NUM_ACTIONS), np.float32)
        onehot[np.arange(B), a_w] = 1
        dyn = np.asarray(predict(dyn, static, onehot), np.float32)
        for b in range(B):
            nxt = env.step(true_s[b], a_r[b])
            v = _view(env, dyn[b], static[b])
            for prev, cur, act, task, out in ((true_s[b], nxt, a_r[b], task_r[b], real),
                                              (views[b], v, a_w[b], task_w[b], wm)):
                m = {k: 0 for k in METRICS}
                count_step(env, prev, cur, act, m)
                m["ego_trips"] += task.update(cur.ego)
                for k in METRICS:
                    out[k][b] += m[k]
            true_s[b] = nxt
            same_action[b] += a_r[b] == a_w[b]
            same_state[b] += (env.encode_dynamic(v) == env.encode_dynamic(nxt)).all()
    return real, wm, {"state": same_state / horizon, "action": same_action / horizon}


def kendall_tau(x, y):
    """순위 일치도(-1~1). 한쪽이라도 동률인 쌍은 세지 않는다."""
    c = d = 0
    for i in range(len(x)):
        for j in range(i + 1, len(x)):
            s = np.sign(x[i] - x[j]) * np.sign(y[i] - y[j])
            c += s > 0
            d += s < 0
    return (c - d) / (c + d) if c + d else float("nan")


def pairwise_order(real_by_pol, wm_by_pol):
    """에피소드마다 정책 두 개씩 비교해, 실제로 차이가 나는 쌍 중 World Model이 같은 쪽을 낫다고 본 비율.
    real_by_pol, wm_by_pol: {정책: (B,) 배열}."""
    names = list(real_by_pol)
    agree = total = 0
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            dr = real_by_pol[names[i]] - real_by_pol[names[j]]
            dw = wm_by_pol[names[i]] - wm_by_pol[names[j]]
            m = dr != 0
            total += int(m.sum())
            agree += int((np.sign(dr[m]) == np.sign(dw[m])).sum())
    return agree / total if total else float("nan"), total

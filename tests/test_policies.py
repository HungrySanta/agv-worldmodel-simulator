"""ego 정책·정책 평가·화면 세션 검사. 사용: python tests/test_policies.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wm.warehouse import ACTIONS, Warehouse  # noqa: E402
from wm.wh_load import exact_predictor  # noqa: E402
from wm.wh_policies import POLICIES, POLICY_NAMES, STAY, EgoTask, sample_ego_stations  # noqa: E402
from wm.wh_policy_eval import METRICS, kendall_tau, pairwise_order, run_policy  # noqa: E402


def episodes(env, n, seed):
    rng = np.random.default_rng(seed)
    S = [env.reset(rng) for _ in range(n)]
    srng = np.random.default_rng(seed + 1)
    return (S, np.stack([env.encode_dynamic(s) for s in S]), np.stack([env.encode_static(s) for s in S]),
            [sample_ego_stations(env, srng, s.ego) for s in S])


def test_exact_model_matches_real():
    """규칙 그대로의 완벽한 모델이면 World Model 안 성적이 실제와 똑같아야 한다(정책 평가 계산 검증)."""
    for agvs in (2, 4, 6):
        env = Warehouse(12, agvs)
        _, dyn, st, stations = episodes(env, 30, agvs)
        for pi, pol in enumerate(POLICY_NAMES):
            real, wm, agree = run_policy(env, exact_predictor(env), dyn, st, stations, pol, 30,
                                         [[1, b, pi] for b in range(30)])
            assert all((real[k] == wm[k]).all() for k in METRICS), (agvs, pol)
            assert (agree["state"] == 1).all() and (agree["action"] == 1).all()


def test_greedy_alone_reaches_goal():
    """다른 AGV가 없으면 최단 경로 정책은 매 step 목표까지 거리를 1씩 줄이며 도착한다."""
    env = Warehouse(12, 1)
    S, _, _, stations = episodes(env, 50, 3)
    for s, (a, b) in zip(S, stations):
        task = EgoTask(a, b)
        d = env.dist_map(task.goal)
        for _ in range(60):
            prev = d[tuple(s.ego)]
            act = POLICIES["greedy"](env, s, task.goal, None)
            s = env.step(s, act)
            if task.update(s.ego):
                break
            assert d[tuple(s.ego)] == prev - 1
        assert task.trips == 1


def test_yield_never_blocked_and_detour_avoids():
    """양보 정책은 막히는 칸으로 가지 않고, 우회 정책은 다른 AGV가 있는 칸을 고르지 않는다(길이 있을 때)."""
    env = Warehouse(12, 6)
    S, _, _, stations = episodes(env, 40, 5)
    for s, (a, b) in zip(S, stations):
        tasks = {p: EgoTask(a, b) for p in ("yield", "detour")}
        states = {p: s.copy() for p in tasks}
        for _ in range(30):
            for p in tasks:
                cur = states[p]
                act = POLICIES[p](env, cur, tasks[p].goal, None)
                nxt = env.step(cur, act)
                if p == "yield" and act != STAY:
                    assert (nxt.ego != cur.ego).any(), "양보 정책이 막혔다"
                if p == "detour" and act != STAY:
                    t = cur.ego + ACTIONS[act]
                    occupied = any((q == t).all() for q in cur.pos)
                    greedy = POLICIES["greedy"](env, cur, tasks[p].goal, None)
                    assert not occupied or act == greedy, "우회 정책이 다른 AGV 칸을 골랐다"
                states[p] = nxt
                tasks[p].update(nxt.ego)


def test_ranking_helpers():
    assert kendall_tau([1, 2, 3], [10, 20, 30]) == 1.0
    assert kendall_tau([1, 2, 3], [30, 20, 10]) == -1.0
    acc, n = pairwise_order({"a": np.array([1, 2]), "b": np.array([0, 2])}, {"a": np.array([5, 0]), "b": np.array([1, 9])})
    assert n == 1 and acc == 1.0


def test_viewer_session():
    """화면 세션: 완벽한 모델이면 정책 평가 모드에서도 실제·예측 성적이 같고, 무작위 재생은 세션 난수를 그대로 쓴다."""
    import os
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import viewer_warehouse as vw
    env = Warehouse(12, 4)
    for pol in POLICY_NAMES:
        s = vw.Session(env, exact_predictor(env), np.random.default_rng(0), policy=pol, closed=True)
        for _ in range(40):
            s.step()
        assert s.cnt_r == s.cnt_w and all(s.matches), pol
    a = vw.Session(env, exact_predictor(env), np.random.default_rng(7))
    rng = np.random.default_rng(7)
    init = env.reset(rng)
    assert (a.init.ego == init.ego).all() and (a.init.pos == init.pos).all()
    acts = [int(a.rng.integers(0, 5)) for _ in range(5)]
    ref = [int(rng.integers(0, 5)) for _ in range(5)]
    assert acts == ref, "세션 난수 흐름이 바뀌면 논문 그림을 재현할 수 없다"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("all ok")

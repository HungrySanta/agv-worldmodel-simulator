"""현실성 규칙(적재·회전·저속) 검사. 사용: python tests/test_realism.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wm.warehouse import WState, Warehouse  # noqa: E402
from wm.wh_load import exact_predictor  # noqa: E402
from wm.wh_policies import POLICY_NAMES, sample_ego_stations  # noqa: E402
from wm.wh_policy_eval import METRICS, run_policy  # noqa: E402

REAL = {"dwell": 2, "rotation": True, "slow_loaded": True}


def lone_agv(env, pos, goal, flag=0, axis=0):
    """ego를 구석에 두고 다른 AGV 하나만 움직이는 상태. goal은 flag에 맞는 정거장."""
    other = np.array([11, 11]) if tuple(goal) != (11, 11) else np.array([11, 0])
    st_a = np.array([goal if flag == 0 else other]); st_b = np.array([goal if flag == 1 else other])
    s = WState(np.array([0, 0]), np.array([pos]), st_a, st_b, np.array([flag]))
    if env.rotation:
        s.axis = np.array([0, axis])
    if env.dwell:
        s.dwell = np.zeros(1, int)
    if env.slow:
        s.prog = np.zeros(1, int)
    return s


def run(env, s, steps):
    out = [s]
    for _ in range(steps):
        s = env.step(s, 4)
        out.append(s)
    return out


def test_dwell():
    """도착하면 정확히 L step 머문 뒤 출발한다."""
    env = Warehouse(12, 2, dwell=2)
    tr = run(env, lone_agv(env, [0, 5], [0, 6]), 5)
    p = [tuple(t.pos[0]) for t in tr]
    assert p[1] == (0, 6) and tr[1].dwell[0] == 2           # 도착 step
    assert p[2] == p[3] == (0, 6) and p[4] != (0, 6)        # 2 step 적재 후 출발
    r = env.stop_reasons(tr[2], tr[3])
    assert r["load"][0] and not r["wait"][0]


def test_rotation():
    """수직 방향으로 가려면 1 step 회전하고, 같은 축의 앞뒤는 바로 간다."""
    env = Warehouse(12, 2, rotation=True)
    tr = run(env, lone_agv(env, [0, 5], [0, 8], axis=0), 4)   # 가로로 가야 하는데 세로 축
    assert tuple(tr[1].pos[0]) == (0, 5) and tr[1].axis[1] == 1
    assert env.stop_reasons(tr[0], tr[1])["turn"][0]
    assert [tuple(t.pos[0]) for t in tr[1:4]] == [(0, 5), (0, 6), (0, 7)]
    # ego: 축과 수직이면 회전, 앞뒤는 바로
    s = lone_agv(env, [11, 11], [11, 0]); s.ego = np.array([0, 0]); s.axis = np.array([0, 0])
    s1 = env.step(s, 3)   # 오른쪽(가로): 회전
    assert (s1.ego == [0, 0]).all() and s1.axis[0] == 1
    s2 = env.step(s1, 3)
    assert (s2.ego == [0, 1]).all()
    s3 = env.step(s2, 2)  # 왼쪽(같은 축 반대 방향): 바로 이동
    assert (s3.ego == [0, 0]).all()


def test_slow_loaded():
    """짐을 실으면(플래그 1) 한 칸에 2 step, 빈 차는 1 step."""
    env = Warehouse(12, 2, slow_loaded=True)
    loaded = [tuple(t.pos[0]) for t in run(env, lone_agv(env, [0, 4], [0, 8], flag=1), 4)]
    empty = [tuple(t.pos[0]) for t in run(env, lone_agv(env, [0, 4], [0, 8], flag=0), 2)]
    assert loaded == [(0, 4), (0, 4), (0, 5), (0, 5), (0, 6)]
    assert empty == [(0, 4), (0, 5), (0, 6)]


def test_invariants():
    """무작위 실행: 충돌 없음, 인코딩 왕복, 대기는 언제나 다른 AGV가 앞을 막은 경우, 30 step 넘는 정지는 드묾."""
    for agvs in (2, 4, 6):
        env = Warehouse(12, agvs, **REAL)
        rng = np.random.default_rng(agvs)
        long_stops = 0
        for _ in range(100):
            s = env.reset(rng)
            run_len = np.zeros(env.K, int)
            for _ in range(60):
                n = env.step(s, int(rng.integers(0, 5)))
                cells = [tuple(n.ego)] + [tuple(p) for p in n.pos]
                assert len(set(cells)) == len(cells), "충돌"
                d = env.decode(env.encode_dynamic(n), env.encode_static(n))
                assert (env.encode_dynamic(d) == env.encode_dynamic(n)).all()
                r = env.stop_reasons(s, n)
                for i in np.nonzero(r["wait"])[0]:
                    t = env.preferred(s, i)
                    occupied = [tuple(s.ego)] + [tuple(p) for p in s.pos] + cells
                    assert tuple(t) in occupied, "막히지 않았는데 대기로 분류"
                run_len = np.where(r["moved"] | r["load"], 0, run_len + 1)
                long_stops += int((run_len == 30).sum())
                s = n
        assert long_stops <= 2, (agvs, long_stops)


def test_old_rules_unchanged():
    """현실성 규칙을 끄면 상태 벡터 크기와 전이가 이전과 같다(저장된 결과·캐시와 호환)."""
    env = Warehouse(12, 4)
    assert env.dyn_dim == 2 + 3 * 3 and env.extra_channels == []
    s = env.reset(np.random.default_rng(0))
    assert s.axis is None and s.dwell is None and s.prog is None


def test_exact_model_policy_eval():
    """완벽한 모델이면 현실성 규칙이 있어도 World Model 안 정책 성적이 실제와 같다."""
    env = Warehouse(12, 4, **REAL)
    rng = np.random.default_rng(3)
    S = [env.reset(rng) for _ in range(20)]
    dyn = np.stack([env.encode_dynamic(s) for s in S]); st = np.stack([env.encode_static(s) for s in S])
    stations = [sample_ego_stations(env, rng, s.ego) for s in S]
    for pi, pol in enumerate(POLICY_NAMES):
        real, wm, agree = run_policy(env, exact_predictor(env), dyn, st, stations, pol, 30, [[2, b, pi] for b in range(20)])
        assert all((real[k] == wm[k]).all() for k in METRICS), pol
        assert (agree["state"] == 1).all()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("all ok")

"""창고 환경 규칙 검사. 실행: python tests/test_warehouse.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wm.warehouse import Warehouse, WState, NUM_ACTIONS, ACTIONS  # noqa: E402


def check_invariants(env, s):
    cells = [tuple(s.ego)] + [tuple(p) for p in s.pos]
    assert len(set(cells)) == len(cells), f"같은 칸 점유: {cells}"
    for c in cells:
        assert not env.blocked_static(np.array(c)), f"선반/벽 위: {c}"


def test_random_rollouts(num_agvs, episodes=300, length=60, seed=0):
    env = Warehouse(12, num_agvs)
    rng = np.random.default_rng(seed)
    stats = {"steps": 0, "wait": 0, "backoff": 0, "arrive": 0, "ego_blocked_agv": 0, "ego_blocked_static": 0, "stuck10": 0, "stuck30": 0}
    for _ in range(episodes):
        s = env.reset(rng)
        check_invariants(env, s)
        still = np.zeros(env.K, dtype=int)
        for _ in range(length):
            a = int(rng.integers(0, NUM_ACTIONS))
            n = env.step(s, a)
            check_invariants(env, n)
            # 한 step에 최대 한 칸, 일방통행 준수
            assert np.abs(n.ego - s.ego).sum() <= 1 and (np.abs(n.pos - s.pos).sum(-1) <= 1).all()
            assert env.allowed(s.ego, n.ego - s.ego) and all(env.allowed(s.pos[i], n.pos[i] - s.pos[i]) for i in range(env.K))
            # ego: 이동 규칙
            t = s.ego + ACTIONS[a]
            if a != 4 and not (n.ego == t).all():
                if not env.allowed(s.ego, ACTIONS[a]):
                    stats["ego_blocked_static"] += 1
                else:
                    assert any((p == t).all() for p in s.pos), "ego가 이유 없이 멈춤"
                    stats["ego_blocked_agv"] += 1
            for i in range(env.K):
                moved = not (n.pos[i] == s.pos[i]).all()
                if not moved:
                    stats["wait"] += 1
                    still[i] += 1
                    if still[i] == 10:
                        stats["stuck10"] += 1
                    if still[i] == 30:
                        stats["stuck30"] += 1
                else:
                    still[i] = 0
                    d = env.dist_map(s.goal(i))
                    if d[n.pos[i][0], n.pos[i][1]] >= d[s.pos[i][0], s.pos[i][1]]:
                        stats["backoff"] += 1
                if n.flag[i] != s.flag[i]:
                    stats["arrive"] += 1
            stats["steps"] += 1
            s = n
    k = max(env.K, 1)
    print(f"AGV {num_agvs}대: steps {stats['steps']}, 다른 AGV 1대·1step당 대기 {stats['wait']/(stats['steps']*k):.3f}, "
          f"비킴 {stats['backoff']/(stats['steps']*k):.4f}, 도착 {stats['arrive']/(stats['steps']*k):.3f}, "
          f"ego 선반·벽 막힘 {stats['ego_blocked_static']/stats['steps']:.3f}, ego AGV 막힘 {stats['ego_blocked_agv']/stats['steps']:.3f}, "
          f"10/30 step 이상 멈춤 {stats['stuck10']}/{stats['stuck30']}")
    return stats


def test_head_on():
    """가로 통로(5행)에서 두 AGV가 마주 보고 지나갈 때 교착 없이 도착하는지, 폭 1 통로가 일방통행인지."""
    env = Warehouse(12, 3)
    assert env.lanes[(3, 4)] == (1, 0) and env.lanes[(3, 7)] == (-1, 0)
    assert not env.allowed(np.array([5, 4]), (-1, 0)) and env.allowed(np.array([1, 4]), (1, 0))
    s = WState(ego=np.array([11, 11]), pos=np.array([[5, 1], [5, 9]]),
               st_a=np.array([[5, 10], [5, 0]]), st_b=np.array([[11, 0], [11, 1]]), flag=np.array([0, 0]))
    arrived = [False, False]
    for t in range(30):
        s2 = env.step(s, 4)
        check_invariants(env, s2)
        for i in range(2):
            if s2.flag[i] != s.flag[i]:
                arrived[i] = True
        s = s2
    print("정면 마주침 해소:", arrived)
    assert all(arrived)


if __name__ == "__main__":
    print(Warehouse(12, 4).shelves.astype(int))
    test_head_on()
    for n in (2, 4, 6):
        test_random_rollouts(n)
    print("all ok")

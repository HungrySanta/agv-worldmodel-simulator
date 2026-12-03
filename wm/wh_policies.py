"""ego AGV 정책: 상태(실제 또는 World Model이 예측한 상태)를 보고 행동을 고른다.

ego도 다른 AGV처럼 자기 정거장 A, B 사이를 왕복하는 작업을 받는다. 정거장은 상태 벡터에 없고 정책만 안다
(World Model 입력은 그대로다). 모든 정책은 같은 모양으로 부른다: policy(env, s, goal, rng) → 행동 번호.

- random : 균등 무작위(학습 데이터를 만든 행동 분포와 같다)
- greedy : 일방통행을 지키는 최단 경로. 다른 AGV는 무시하므로 막히면 그 자리에서 기다리게 된다.
- yield  : 최단 경로를 따르되, 가려는 칸에 다른 AGV가 있거나 다른 AGV가 그 칸으로 들어오려 하면 기다린다.
- detour : 다른 AGV가 있는 칸을 장애물로 보고 다시 찾은 최단 경로로 우회한다(길이 없으면 greedy와 같다).
"""
from collections import deque

import numpy as np

from .warehouse import ACTIONS, NEIGHBORS, NUM_ACTIONS

STAY = 4
POLICY_NAMES = ["random", "greedy", "yield", "detour"]
POLICY_KO = {"random": "무작위", "greedy": "최단 경로", "yield": "양보", "detour": "우회"}


def _step_toward(env, cell, dist):
    """dist가 하나 줄어드는 이웃으로 가는 행동(동률이면 상·하·좌·우 순). 없으면 정지."""
    r, c = int(cell[0]), int(cell[1])
    cur = dist[r, c]
    if cur == 0 or cur >= 10 ** 6:
        return STAY
    for a, (dr, dc) in enumerate(NEIGHBORS):
        q = (r + dr, c + dc)
        if env.allowed((r, c), (dr, dc)) and dist[q] == cur - 1:
            return a
    return STAY


def _dist_avoiding(env, goal, blocked):
    """blocked 칸을 지나지 않고 goal까지 가는 최단 거리(일방통행 지킴, 역방향 BFS)."""
    n = env.n
    d = np.full((n, n), 10 ** 6, dtype=np.int32)
    g = (int(goal[0]), int(goal[1]))
    d[g] = 0
    q = deque([g])
    while q:
        r, c = q.popleft()
        for dr, dc in NEIGHBORS:
            x = (r - dr, c - dc)
            if 0 <= x[0] < n and 0 <= x[1] < n and not env.shelves[x] and x not in blocked \
                    and env.allowed(x, (dr, dc)) and d[x] > d[r, c] + 1:
                d[x] = d[r, c] + 1
                q.append(x)
    return d


def policy_random(env, s, goal, rng):
    return int(rng.integers(0, NUM_ACTIONS))


def policy_greedy(env, s, goal, rng):
    return _step_toward(env, s.ego, env.dist_map(goal))


def policy_yield(env, s, goal, rng):
    a = policy_greedy(env, s, goal, rng)
    if a == STAY:
        return a
    t = s.ego + ACTIONS[a]
    for i in range(env.K):
        if (s.pos[i] == t).all() or (env.preferred(s, i) == t).all():
            return STAY
    return a


def policy_detour(env, s, goal, rng):
    blocked = {(int(p[0]), int(p[1])) for p in s.pos}
    g = (int(goal[0]), int(goal[1]))
    blocked.discard(g)
    a = _step_toward(env, s.ego, _dist_avoiding(env, goal, blocked))
    if a == STAY and (s.ego != goal).any():
        return policy_greedy(env, s, goal, rng)
    return a


POLICIES = {"random": policy_random, "greedy": policy_greedy, "yield": policy_yield, "detour": policy_detour}


def sample_ego_stations(env, rng, start):
    """ego의 두 정거장(서로 다르고 출발 칸이 아닌 빈 칸)."""
    cells = [c for c in env.free if c != (int(start[0]), int(start[1]))]
    a, b = rng.choice(len(cells), size=2, replace=False)
    return np.array(cells[a]), np.array(cells[b])


class EgoTask:
    """ego의 왕복 작업 상태: 지금 목표 정거장, 완료한 도착 횟수, 남은 적재 정지 step.
    hold_steps(환경의 적재 시간)가 있으면 도착 뒤 그만큼 정책과 상관없이 정지한다(다른 AGV의 적재 규칙과 같게)."""

    def __init__(self, st_a, st_b, hold_steps=0):
        self.st = (np.asarray(st_a), np.asarray(st_b))
        self.flag, self.trips = 0, 0
        self.hold_steps, self.hold = int(hold_steps), 0

    def act(self, policy, env, s, rng):
        """적재 중이면 정지, 아니면 정책의 행동."""
        if self.hold > 0:
            self.hold -= 1
            return STAY
        return policy(env, s, self.goal, rng)

    @property
    def goal(self):
        return self.st[self.flag]

    def update(self, ego):
        """ego가 목표에 닿으면 도착으로 세고 목표를 바꾼다. 도착했으면 True."""
        if (np.asarray(ego) == self.goal).all():
            self.trips += 1
            self.flag ^= 1
            self.hold = self.hold_steps
            return True
        return False

    def copy(self):
        t = EgoTask(*self.st, hold_steps=self.hold_steps)
        t.flag, t.trips, t.hold = self.flag, self.trips, self.hold
        return t

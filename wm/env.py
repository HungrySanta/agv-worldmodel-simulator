"""설정 가능한 2D Grid World 환경.

상태 구성: Agent 좌표, 목표 좌표, 장애물 배치(고정), 이동 객체의 좌표와 방향.
- Agent: 상/하/좌/우/정지. 경계나 장애물 쪽으로 가면 제자리.
- 이동 객체: 매 step 현재 방향으로 한 칸. 막히면 방향을 반대로 바꿔 한 칸(그쪽도 막히면 제자리).
- Agent와 이동 객체는 서로 막지 않는다.
"""
from dataclasses import dataclass

import numpy as np

# 행동: 0=상, 1=하, 2=좌, 3=우, 4=정지. 좌표는 (row, col).
ACTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1), (0, 0)]
ACTION_NAMES = ["up", "down", "left", "right", "stay"]
NUM_ACTIONS = len(ACTIONS)
# 이동 객체 방향: 0=상, 1=하, 2=좌, 3=우
DIRS = ACTIONS[:4]
REVERSE = [1, 0, 3, 2]


@dataclass
class State:
    agent: np.ndarray      # (2,)
    goal: np.ndarray       # (2,)
    obstacles: np.ndarray  # (N, N) bool
    movers: np.ndarray     # (M, 2)
    mover_dirs: np.ndarray  # (M,) int

    def copy(self):
        return State(self.agent.copy(), self.goal.copy(), self.obstacles,
                     self.movers.copy(), self.mover_dirs.copy())


class GridWorld:
    def __init__(self, grid_size=10, num_obstacles=8, num_movers=2):
        self.n = grid_size
        self.num_obstacles = num_obstacles
        self.num_movers = num_movers

    def _blocked(self, obstacles, pos):
        r, c = pos
        return not (0 <= r < self.n and 0 <= c < self.n) or obstacles[r, c]

    def reset(self, rng):
        """무작위 초기 상태. 모든 객체는 서로 다른 빈 칸에서 시작한다."""
        cells = rng.permutation(self.n * self.n)
        k = 0
        obstacles = np.zeros((self.n, self.n), dtype=bool)
        for _ in range(self.num_obstacles):
            obstacles[divmod(cells[k], self.n)] = True
            k += 1
        agent = np.array(divmod(cells[k], self.n)); k += 1
        goal = np.array(divmod(cells[k], self.n)); k += 1
        movers = np.array([divmod(cells[k + i], self.n) for i in range(self.num_movers)]).reshape(-1, 2)
        mover_dirs = rng.integers(0, 4, size=self.num_movers)
        return State(agent, goal, obstacles, movers, mover_dirs)

    def step(self, s, action):
        nxt = s.copy()
        cand = s.agent + ACTIONS[action]
        if not self._blocked(s.obstacles, cand):
            nxt.agent = cand
        for i in range(self.num_movers):
            d = int(s.mover_dirs[i])
            cand = s.movers[i] + DIRS[d]
            if self._blocked(s.obstacles, cand):
                d = REVERSE[d]
                cand = s.movers[i] + DIRS[d]
                if self._blocked(s.obstacles, cand):
                    cand = s.movers[i]
            nxt.movers[i] = cand
            nxt.mover_dirs[i] = d
        return nxt


# ---- 벡터 인코딩 ----
# 동적 부분(예측 대상): agent(2) + movers(M*2) + mover 방향 one-hot(M*4). 좌표는 [0, 1]로 정규화.
# 정적 부분(입력 전용): goal(2) + obstacle mask(N*N).

def dynamic_dim(num_movers):
    return 2 + num_movers * 2 + num_movers * 4


def static_dim(grid_size):
    return 2 + grid_size * grid_size


def encode_dynamic(s, n):
    scale = n - 1
    dirs = np.zeros((len(s.mover_dirs), 4), dtype=np.float32)
    dirs[np.arange(len(s.mover_dirs)), s.mover_dirs] = 1.0
    return np.concatenate([s.agent / scale, (s.movers / scale).ravel(), dirs.ravel()]).astype(np.float32)


def encode_static(s, n):
    return np.concatenate([s.goal / (n - 1), s.obstacles.ravel().astype(np.float32)]).astype(np.float32)


def decode_dynamic(vec, n, num_movers):
    """연속 벡터 → (agent 좌표, mover 좌표, mover 방향). 좌표는 칸 단위 실수."""
    scale = n - 1
    agent = vec[..., 0:2] * scale
    movers = vec[..., 2:2 + 2 * num_movers].reshape(*vec.shape[:-1], num_movers, 2) * scale
    dirs = vec[..., 2 + 2 * num_movers:].reshape(*vec.shape[:-1], num_movers, 4).argmax(-1)
    return agent, movers, dirs

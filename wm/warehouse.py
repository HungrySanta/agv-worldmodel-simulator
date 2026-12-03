"""다중 AGV 물류 창고 환경.

- 격자: n×n, 선반(이동 불가)은 2×3 블록을 고정 배치한다. 선반 사이 세로 통로는 폭 1이며 일방통행이다
  (왼쪽부터 아래, 위, 아래 ... 방향을 번갈아). 폭 1 통로에서 마주쳐 생기는 교착을 막기 위한 규칙이다.
- 자기(ego) AGV: 행동(상/하/좌/우/정지)대로 움직이고, 선반·벽·역주행·다른 AGV에 막히면 제자리.
- 다른 AGV(K대): 각자 두 정거장(A, B) 사이를 최단 경로로 왕복한다. 도착하면 목표를 바꾼다.
  * 다음 칸이 다른 AGV로 막혀 있으면 대기한다(정체).
  * 우선순위가 높은 AGV와 정면으로 마주치면(서로 상대 칸으로 가려 하면) 비어 있는 이웃 칸으로 비킨다.
  * 갱신 순서(우선순위): ego, 다른 AGV 0, 1, ... 앞 AGV의 이동 결과를 반영해 차례로 처리한다.
- 모든 규칙이 결정적이며 현재 상태와 ego 행동만으로 다음 상태가 정해진다. 실제 충돌(같은 칸 점유)은 일어나지 않는다.

현실성 규칙(설정으로 켠다. 모두 끄면 위 규칙과 똑같이 동작하고 상태 벡터도 같다):
- dwell=L      : 다른 AGV가 정거장에 도착하면 L step 동안 멈춰 적재·하역한 뒤 출발한다.
- rotation     : 모든 AGV(ego 포함)는 주행 축(세로/가로)을 가진다. 축과 같은 방향으로는 앞뒤로 바로 가지만,
                 수직 방향으로 가려면 먼저 1 step 동안 제자리에서 회전한다.
- slow_loaded  : 짐을 실은 다른 AGV(A → B 구간, 플래그 1)는 절반 속도로 간다. 한 칸 가는 데 2 step이 걸린다
                 (첫 step은 출발 준비로 제자리, 다음 step에 이동). 비킬 때는 바로 움직인다.
멈춤의 원인은 구분한다. 정체(대기)는 "다른 AGV에 막혀 멈춤"만이고, 적재·회전·저속 준비로 멈춘 것은 정체가 아니다.
"""
from collections import deque
from dataclasses import dataclass

import numpy as np

ACTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1), (0, 0)]
ACTION_NAMES = ["up", "down", "left", "right", "stay"]
NUM_ACTIONS = 5
NEIGHBORS = ACTIONS[:4]


def axis_of(delta):
    """이동 방향의 축: 0 = 세로(상·하), 1 = 가로(좌·우)."""
    return 0 if int(delta[0]) != 0 else 1


@dataclass
class WState:
    ego: np.ndarray       # (2,)
    pos: np.ndarray       # (K, 2) 다른 AGV 위치
    st_a: np.ndarray      # (K, 2) 정거장 A
    st_b: np.ndarray      # (K, 2) 정거장 B
    flag: np.ndarray      # (K,) 0: A로 가는 중, 1: B로 가는 중(짐을 실음)
    axis: np.ndarray = None   # (1+K,) 주행 축(ego 먼저), rotation일 때만
    dwell: np.ndarray = None  # (K,) 남은 적재 step, dwell일 때만
    prog: np.ndarray = None   # (K,) 저속 이동 준비(1이면 다음 step에 이동), slow_loaded일 때만

    def copy(self):
        c = lambda a: None if a is None else a.copy()
        return WState(self.ego.copy(), self.pos.copy(), self.st_a, self.st_b, self.flag.copy(),
                      c(self.axis), c(self.dwell), c(self.prog))

    def goal(self, i):
        return self.st_b[i] if self.flag[i] else self.st_a[i]


def warehouse_shelves(n):
    m = np.zeros((n, n), dtype=bool)
    for r0 in range(2, n - 2, 5):
        if r0 + 2 > n - 3:
            break
        for c0 in range(2, n - 2, 3):
            if c0 + 1 > n - 3:
                break
            m[r0:r0 + 3, c0:c0 + 2] = True
    return m


def one_way_lanes(shelves):
    """선반 사이 폭 1 세로 통로 칸 → 허용 방향. 왼쪽 통로부터 아래(+1), 위(-1)를 번갈아 준다."""
    n = shelves.shape[0]
    lanes, k = {}, 0
    for c in range(1, n - 1):
        rows = [r for r in range(n) if not shelves[r, c] and shelves[r, c - 1] and shelves[r, c + 1]]
        if not rows:
            continue
        d = (1, 0) if k % 2 == 0 else (-1, 0)
        for r in rows:
            lanes[(r, c)] = d
        k += 1
    return lanes


class Warehouse:
    def __init__(self, grid_size=12, num_agvs=4, one_way=True, dwell=0, rotation=False, slow_loaded=False):
        """one_way=False는 일방통행 없이(교착 확인용, tests/diag_deadlock.py) 쓴다. 실험은 모두 True.
        dwell, rotation, slow_loaded는 현실성 규칙(모듈 설명 참고)."""
        self.n = grid_size
        self.K = num_agvs - 1
        self.shelves = warehouse_shelves(grid_size)
        self.lanes = one_way_lanes(self.shelves) if one_way else {}
        self.free = [(r, c) for r in range(grid_size) for c in range(grid_size) if not self.shelves[r, c]]
        self.dwell, self.rotation, self.slow = int(dwell), bool(rotation), bool(slow_loaded)
        self._dist = {}

    # ---- 경로 ----
    def blocked_static(self, cell):
        r, c = int(cell[0]), int(cell[1])
        return not (0 <= r < self.n and 0 <= c < self.n) or self.shelves[r, c]

    def allowed(self, cell, delta):
        """cell에서 delta 방향으로 한 칸 이동할 수 있는가(선반·벽·일방통행 규칙)."""
        dr, dc = int(delta[0]), int(delta[1])
        if dr == 0 and dc == 0:
            return True
        x = (int(cell[0]), int(cell[1]))
        y = (x[0] + dr, x[1] + dc)
        if self.blocked_static(y):
            return False
        for c in (x, y):
            if c in self.lanes and self.lanes[c] != (dr, dc):
                return False
        return True

    def dist_map(self, goal):
        """각 칸에서 goal까지 일방통행을 지킨 최단 거리(역방향 BFS)."""
        key = (int(goal[0]), int(goal[1]))
        if key not in self._dist:
            d = np.full((self.n, self.n), 10 ** 6, dtype=np.int32)
            d[key] = 0
            q = deque([key])
            while q:
                r, c = q.popleft()
                for dr, dc in NEIGHBORS:
                    x = (r - dr, c - dc)
                    if 0 <= x[0] < self.n and 0 <= x[1] < self.n and not self.shelves[x] \
                            and self.allowed(x, (dr, dc)) and d[x] > d[r, c] + 1:
                        d[x] = d[r, c] + 1
                        q.append(x)
            self._dist[key] = d
        return self._dist[key]

    def preferred(self, s, i):
        """다른 AGV i가 다른 AGV를 무시할 때 가려는 칸(최단 경로 다음 칸, 동률이면 상·하·좌·우 순)."""
        p, d = s.pos[i], self.dist_map(s.goal(i))
        cur = d[p[0], p[1]]
        if cur == 0:
            return p.copy()
        for dr, dc in NEIGHBORS:
            q = p + (dr, dc)
            if self.allowed(p, (dr, dc)) and d[q[0], q[1]] == cur - 1:
                return q
        return p.copy()

    # ---- 초기화 ----
    def reset(self, rng):
        cells = [self.free[i] for i in rng.permutation(len(self.free))]
        ego = np.array(cells[0])
        pos = np.array(cells[1:1 + self.K]).reshape(-1, 2)
        st_a, st_b = [], []
        for _ in range(self.K):
            a, b = rng.choice(len(self.free), size=2, replace=False)
            st_a.append(self.free[a]); st_b.append(self.free[b])
        st_a = np.array(st_a).reshape(-1, 2); st_b = np.array(st_b).reshape(-1, 2)
        flag = rng.integers(0, 2, size=self.K)
        s = WState(ego, pos, st_a, st_b, flag)
        # 현실성 규칙의 초기값(규칙을 끄면 난수를 쓰지 않아 기존 데이터가 그대로 재현된다)
        if self.rotation:
            s.axis = rng.integers(0, 2, size=1 + self.K)
        if self.dwell:
            s.dwell = np.zeros(self.K, dtype=int)
        if self.slow:
            s.prog = np.zeros(self.K, dtype=int)
        for i in range(self.K):  # 이미 목표에 있으면 다음 목표로
            if (s.pos[i] == s.goal(i)).all():
                s.flag[i] ^= 1
        return s

    # ---- 전이 ----
    def step(self, s, action, interactions=True):
        """interactions=False이면 AGV끼리 막히는 것을 무시한다(상호작용 무시 기준 모델용).
        적재·회전·저속 규칙은 interactions와 상관없이 적용한다."""
        nxt = s.copy()
        K = self.K
        targets = [s.ego + ACTIONS[action]] + [self.preferred(s, i) for i in range(K)]
        cur = [s.ego.copy()] + [s.pos[i].copy() for i in range(K)]   # 차례로 갱신되는 현재 위치
        if interactions and (self.dwell or self.rotation or self.slow):
            self._swap_trapped_yield(targets, cur)
        for g in range(K + 1):
            i = g - 1
            if g and self.dwell and nxt.dwell[i] > 0:   # 적재·하역 중
                nxt.dwell[i] -= 1
                continue
            t = targets[g]
            if (t == cur[g]).all():
                continue
            delta = t - cur[g]
            if not self.allowed(cur[g], delta):   # ego만 해당(다른 AGV의 선호 칸은 항상 통행 가능)
                continue
            occ = [] if not interactions else [h for h in range(K + 1) if h != g and (cur[h] == t).all()]
            if not occ:
                # 갈 칸이 비어 있을 때만 회전·출발 준비를 한다(막혀 있을 때 돌면 비킴과 번갈아 도는 교착이 생긴다).
                if self.rotation and nxt.axis[g] != axis_of(delta):   # 수직 방향: 이번 step은 회전
                    nxt.axis[g] = axis_of(delta)
                    continue
                if g and self.slow and s.flag[i] == 1 and nxt.prog[i] == 0:   # 짐을 실으면 출발 준비 1 step
                    nxt.prog[i] = 1
                    continue
                cur[g] = t
                if g and self.slow:
                    nxt.prog[i] = 0
                continue
            if g == 0:
                continue                         # ego는 막히면 제자리
            j = occ[0]
            head_on = j < g and (targets[j] == cur[g]).all()
            if head_on:                          # 우선순위 높은 AGV와 정면: 비어 있는 이웃 칸으로 비킨다
                # 회전이 있으면 지금 축 방향(앞뒤)의 빈 칸을 먼저 고른다(회전 없이 바로 비킬 수 있게).
                order = NEIGHBORS if not self.rotation else \
                    sorted(NEIGHBORS, key=lambda d: axis_of(d) != nxt.axis[g])
                for dr, dc in order:
                    q = cur[g] + (dr, dc)
                    if not self.allowed(cur[g], (dr, dc)) or (q == cur[j]).all():
                        continue
                    if any((cur[h] == q).all() for h in range(K + 1) if h != g):
                        continue
                    if self.rotation and nxt.axis[g] != axis_of((dr, dc)):
                        nxt.axis[g] = axis_of((dr, dc))   # 비킬 방향으로 먼저 회전
                    else:
                        cur[g] = q
                        if self.slow:
                            nxt.prog[i] = 0
                    break
            # 그 밖에는 대기
        nxt.ego = cur[0]
        for i in range(K):
            nxt.pos[i] = cur[i + 1]
            if (nxt.pos[i] == nxt.goal(i)).all():
                nxt.flag[i] ^= 1
                if self.dwell:
                    nxt.dwell[i] = self.dwell
                if self.slow:
                    nxt.prog[i] = 0
        return nxt

    def _free_neighbor(self, cell, occupied, avoid=None):
        """cell에서 갈 수 있고 비어 있는 이웃 칸(상·하·좌·우 순). 없으면 None."""
        for dr, dc in NEIGHBORS:
            q = (int(cell[0]) + dr, int(cell[1]) + dc)
            if self.allowed(cell, (dr, dc)) and q not in occupied and q != avoid:
                return np.array(q)
        return None

    def _swap_trapped_yield(self, targets, cur):
        """현실성 규칙을 켰을 때만: 정면으로 마주친 우선순위 낮은 AGV가 사방이 막혀 비킬 수 없으면,
        우선순위 높은 쪽(ego 제외)이 대신 빈 이웃 칸으로 비킨다. 회전으로 AGV가 느려져 생기는 포위 교착을 푼다."""
        occupied = {(int(c[0]), int(c[1])) for c in cur}
        for g in range(2, len(cur)):
            t = targets[g]
            js = [h for h in range(1, g) if (cur[h] == t).all() and (targets[h] == cur[g]).all()]
            if not js or self._free_neighbor(cur[g], occupied) is not None:
                continue
            j = js[0]
            esc = self._free_neighbor(cur[j], occupied, avoid=(int(cur[g][0]), int(cur[g][1])))
            if esc is not None:
                targets[j] = esc

    def stop_reasons(self, prev, cur):
        """다른 AGV별로 prev → cur에서 왜 멈췄는지(또는 움직였는지). 실제와 예측(반올림한 상태) 모두에 쓴다.
        반환: dict of (K,) bool — moved, turn(회전), load(적재), prep(저속 출발 준비), wait(다른 AGV에 막혀 대기)."""
        K = self.K
        moved = (cur.pos != prev.pos).any(-1) if K else np.zeros(0, bool)
        turn = (cur.axis[1:] != prev.axis[1:]) & ~moved if self.rotation else np.zeros(K, bool)
        load = (prev.dwell > 0) & ~moved if self.dwell else np.zeros(K, bool)
        prep = (prev.prog == 0) & (cur.prog == 1) & ~moved if self.slow else np.zeros(K, bool)
        wait = ~moved & ~turn & ~load & ~prep
        return {"moved": moved, "turn": turn, "load": load, "prep": prep, "wait": wait}

    # ---- 벡터 인코딩 ----
    # 동적(예측 대상): ego(2) + 다른 AGV 위치(2K) + 목표 플래그(K) [+ 주행 축(1+K)] [+ 남은 적재(K)/L] [+ 저속 준비(K)].
    # 좌표는 [0, 1]로 정규화. 정적(입력 전용): 선반 마스크(n*n) + 정거장 A, B(4K).
    @property
    def extra_channels(self):
        """AGV별 추가 상태 채널 [(이름, 동적 벡터 안 시작 위치, ego 포함 여부)]. 모델이 AGV별로 읽는다."""
        ch, off = [], 2 + 3 * self.K
        if self.rotation:
            ch.append(("axis", off, True)); off += 1 + self.K
        if self.dwell:
            ch.append(("dwell", off, False)); off += self.K
        if self.slow:
            ch.append(("prog", off, False)); off += self.K
        return ch

    @property
    def dyn_dim(self):
        return 2 + 3 * self.K + (1 + self.K if self.rotation else 0) + (self.K if self.dwell else 0) \
            + (self.K if self.slow else 0)

    @property
    def static_dim(self):
        return self.n * self.n + 4 * self.K

    @property
    def num_positions(self):
        return 1 + self.K

    def encode_dynamic(self, s):
        sc = self.n - 1
        parts = [s.ego / sc, (s.pos / sc).ravel(), s.flag.astype(np.float32)]
        if self.rotation:
            parts.append(s.axis.astype(np.float32))
        if self.dwell:
            parts.append(s.dwell / self.dwell)
        if self.slow:
            parts.append(s.prog.astype(np.float32))
        return np.concatenate(parts).astype(np.float32)

    def encode_static(self, s):
        sc = self.n - 1
        return np.concatenate([self.shelves.ravel().astype(np.float32), (s.st_a / sc).ravel(),
                               (s.st_b / sc).ravel()]).astype(np.float32)

    def decode(self, dyn, static):
        """벡터 → WState(위치는 반올림·클리핑, 플래그·축·저속 준비는 0.5 기준, 남은 적재는 반올림)."""
        sc = self.n - 1
        K = self.K
        r = lambda v: np.clip(np.round(v * sc), 0, sc).astype(int)
        ego = r(dyn[0:2])
        pos = r(dyn[2:2 + 2 * K]).reshape(K, 2)
        flag = (dyn[2 + 2 * K:2 + 3 * K] > 0.5).astype(int)
        nn_ = self.n * self.n
        st_a = r(static[nn_:nn_ + 2 * K]).reshape(K, 2)
        st_b = r(static[nn_ + 2 * K:nn_ + 4 * K]).reshape(K, 2)
        s = WState(ego, pos, st_a, st_b, flag)
        for name, off, with_ego in self.extra_channels:
            v = dyn[off:off + (1 + K if with_ego else K)]
            if name == "axis":
                s.axis = (v > 0.5).astype(int)
            elif name == "dwell":
                s.dwell = np.clip(np.round(v * self.dwell), 0, self.dwell).astype(int)
            else:
                s.prog = (v > 0.5).astype(int)
        return s

    def positions(self, dyn):
        """(..., D) → (..., 1+K, 2) 칸 단위 실수 좌표."""
        return dyn[..., :2 + 2 * self.K].reshape(*dyn.shape[:-1], 1 + self.K, 2) * (self.n - 1)

    def flags(self, dyn):
        return dyn[..., 2 + 2 * self.K:2 + 3 * self.K]

    def extras_int(self, dyn):
        """(..., D) → (..., 1+K, X) AGV별 추가 상태를 정수로(ego에 없는 채널은 0). 추가 상태가 없으면 X=0."""
        K, outs = self.K, []
        for name, off, with_ego in self.extra_channels:
            v = dyn[..., off:off + (1 + K if with_ego else K)]
            if not with_ego:
                v = np.concatenate([np.zeros_like(v[..., :1]), v], -1)
            outs.append(np.clip(np.round(v * self.dwell), 0, self.dwell) if name == "dwell" else (v > 0.5))
        if not outs:
            return np.zeros((*dyn.shape[:-1], 1 + K, 0), int)
        return np.stack(outs, -1).astype(int)


def generate_episodes(env, num_episodes, length, rng):
    """ego 행동은 균등 무작위. 반환: dyn (E, L+1, D), static (E, S), actions (E, L)."""
    dyn, static, actions = [], [], []
    for _ in range(num_episodes):
        s = env.reset(rng)
        acts = rng.integers(0, NUM_ACTIONS, size=length)
        traj = [env.encode_dynamic(s)]
        for a in acts:
            s = env.step(s, int(a))
            traj.append(env.encode_dynamic(s))
        dyn.append(np.stack(traj)); static.append(env.encode_static(s)); actions.append(acts)
    return {"dyn": np.stack(dyn), "static": np.stack(static), "actions": np.stack(actions)}


def make_splits(env, cfg_data, seed):
    rng = np.random.default_rng(seed)
    L = cfg_data["episode_length"]
    return {split: generate_episodes(env, cfg_data[f"{split}_episodes"], L, rng)
            for split in ("train", "valid", "test")}

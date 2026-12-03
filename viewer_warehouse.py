"""다중 AGV 창고: 실제 환경과 World Model 예측을 나란히 보여 주는 시뮬레이터 화면.

사용:
  python viewer_warehouse.py --run results/wh_agv4                 # 학습된 AGV 단위 모델(seed 0)
  python viewer_warehouse.py --run results/wh_agv6 --model-seed 1 --seed 7
  python viewer_warehouse.py --run results/wh_agv4 --policy greedy --closed
  AGV_WorldModel_Simulator.exe --agvs 6 --policy yield         # 실행 파일: 내장 모델(AGV 2·4·6대) 중 선택
  python viewer_warehouse.py --run results/wh_agv4 --screenshot out.png --steps 8

조작:
  Space  자동 재생/정지          →  한 step(ego는 선택한 정책대로)
  P      ego 정책 바꾸기(무작위 → 최단 경로 → 양보 → 우회, 처음부터 다시)
  C      판단 방식 바꾸기: 같은 행동 재생 ↔ 정책 평가(World Model 쪽 ego가 예측 상태를 보고 스스로 판단)
  M      수동 모드 전환          수동 모드: ↑↓←→ 이동, S 정지(두 판에 같은 행동)
  2 4 6  AGV 대수 바꾸기(그 대수로 학습한 모델이 있을 때)
  Y      예측을 실제 상태로 재동기화   R  처음부터   N  새 초기 상태   G  화면 저장   Esc  종료

왼쪽은 실제 창고, 오른쪽은 World Model 예측이다. 오른쪽의 윤곽선은 실제 위치이고, 틀린 AGV는 빨간 테두리로 표시한다.
노란 테두리는 그 step에 대기(정체)한 AGV다(왼쪽: 실제, 오른쪽: 예측). 파란 사각형 EA, EB는 ego의 두 정거장이다.
아래 "성적" 줄은 같은 정책을 실제와 World Model 안에서 실행했을 때의 누적 성적이다(정책 평가).
"""
import argparse
import json
import copy
import sys
from pathlib import Path

import numpy as np
import pygame

from wm.warehouse import ACTION_NAMES, NUM_ACTIONS
from wm.wh_load import load_model
from wm.wh_policies import POLICIES, POLICY_KO, POLICY_NAMES, EgoTask, sample_ego_stations
from wm.wh_policy_eval import METRICS, count_step

CELL, PAD, TOP = 40, 24, 58
COL = {"bg": (248, 248, 246), "grid": (222, 222, 218), "shelf": (120, 98, 72), "text": (30, 30, 30),
       "sub": (110, 110, 110), "bad": (215, 40, 40), "wait": (240, 190, 0), "panel": (255, 255, 255),
       "ego": (42, 111, 219), "line": (42, 111, 219), "lane": (200, 200, 195)}
AGV_COLORS = [(224, 85, 61), (46, 160, 90), (150, 80, 190), (230, 140, 30), (20, 150, 160), (200, 70, 140)]
KEY_ACTION = {pygame.K_UP: 0, pygame.K_DOWN: 1, pygame.K_LEFT: 2, pygame.K_RIGHT: 3, pygame.K_s: 4}
KEY_AGVS = {pygame.K_2: 2, pygame.K_4: 4, pygame.K_6: 6, pygame.K_KP2: 2, pygame.K_KP4: 4, pygame.K_KP6: 6}
ACTION_KO = ["상", "하", "좌", "우", "정지"]


def resource(rel):
    """PyInstaller로 묶었을 때는 압축 해제 폴더에서, 아니면 이 파일 기준으로 찾는다."""
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    return base / rel


def _state_seed(s):
    """초기 상태로 정해지는 seed(세션 난수를 소비하지 않으므로 기존 화면 재현에 영향을 주지 않는다)."""
    return abs(hash((tuple(int(v) for v in s.ego), tuple(int(v) for v in s.pos.ravel())))) % (2 ** 31)


class Session:
    """실제 창고와 World Model 예측을 한 step씩 함께 진행한다.
    policy: ego 정책 이름. closed=False면 실제 쪽 정책의 행동을 예측에도 그대로 넣고(행동 재생),
    closed=True면 예측 쪽 ego도 예측 상태를 보고 같은 정책으로 스스로 행동을 고른다(정책 평가)."""

    def __init__(self, env, model, rng, policy="random", closed=False):
        self.env, self.model, self.rng = env, model, rng
        self.policy, self.closed = policy, closed
        self.new_start()

    def new_start(self):
        self.init = self.env.reset(self.rng)
        seed = _state_seed(self.init)
        self.stations = sample_ego_stations(self.env, np.random.default_rng(seed), self.init.ego)
        self.policy_seed = seed + 1
        self.reset()

    def reset(self):
        self.true = self.init.copy()
        self.static = self.env.encode_static(self.true)[None]
        self.pred = self.env.encode_dynamic(self.true)[None]
        self.prev_true, self.prev_pred = self.true.copy(), self.pred.copy()
        self.k, self.first_err, self.last_action, self.last_action_w, self.last_events = 0, None, None, None, []
        self.history = [0.0]
        self.task_r = EgoTask(*self.stations, hold_steps=self.env.dwell)
        self.task_w = self.task_r.copy()
        self.rng_r = np.random.default_rng(self.policy_seed)
        self.rng_w = np.random.default_rng(self.policy_seed)
        self.cnt_r = {k: 0 for k in METRICS}
        self.cnt_w = {k: 0 for k in METRICS}
        self.matches = []
        self.wait_tp = self.wait_fp = self.wait_fn = 0

    def resync(self):
        self.prev_pred = self.pred.copy()
        self.pred = self.env.encode_dynamic(self.true)[None]
        self.task_w = self.task_r.copy()
        self.rng_w = copy.deepcopy(self.rng_r)
        self.history.append(0.0)
        self.last_events = ["재동기화"]

    def pred_view(self, vec=None):
        return self.env.decode((self.pred if vec is None else vec)[0], self.static[0])

    def step(self, action=None):
        """action을 주면(수동·무작위 재생) 두 판에 같은 행동을, 주지 않으면 정책으로 행동을 고른다."""
        env = self.env
        before = self.true
        view_before = self.pred_view()
        if action is None:
            pol = POLICIES[self.policy]
            action = self.task_r.act(pol, env, before, self.rng_r)
            a_w = self.task_w.act(pol, env, view_before, self.rng_w) if self.closed else action
        else:
            a_w = action
        self.prev_true, self.prev_pred = before, self.pred.copy()
        self.true = env.step(before, action)
        a = np.zeros((1, NUM_ACTIONS), np.float32); a[0, a_w] = 1
        self.pred = np.asarray(self.model(self.pred.astype(np.float32), self.static, a), dtype=np.float32)
        self.k += 1
        self.last_action, self.last_action_w = action, a_w
        # 성적(정책 평가): 실제와 예측을 같은 정의로 센다
        count_step(env, before, self.true, action, self.cnt_r)
        arrived = self.task_r.update(self.true.ego)
        self.cnt_r["ego_trips"] += arrived
        view = self.pred_view()
        count_step(env, view_before, view, a_w, self.cnt_w)
        self.cnt_w["ego_trips"] += self.task_w.update(view.ego)
        ev = []
        t = before.ego + np.array([(-1, 0), (1, 0), (0, -1), (0, 1), (0, 0)][action])
        ego_turn = env.rotation and self.true.axis[0] != before.axis[0]
        if ego_turn:
            ev.append("ego 회전")
        elif action != 4 and (self.true.ego == before.ego).all():
            ev.append("ego가 다른 AGV에 막힘" if any((p == t).all() for p in before.pos) else "ego가 선반·벽·역주행에 막힘")
        rs = env.stop_reasons(before, self.true) if env.K else None
        for i in range(env.K):
            if not rs["moved"][i]:
                why = "회전" if rs["turn"][i] else "적재" if rs["load"][i] else "출발 준비" if rs["prep"][i] else "대기"
                ev.append(f"AGV{i + 1} {why}")
            else:
                d = env.dist_map(before.goal(i))
                if d[self.true.pos[i][0], self.true.pos[i][1]] >= d[before.pos[i][0], before.pos[i][1]]:
                    ev.append(f"AGV{i + 1} 비킴")
            if self.true.flag[i] != before.flag[i]:
                ev.append(f"AGV{i + 1} 도착")
        if arrived:
            ev.append("ego 도착")
        self.last_events = ev
        err = self.errors()
        self.history.append(err["mae"])
        self.matches.append(err["full"])
        if self.first_err is None and not err["full"]:
            self.first_err = self.k
        tw, pw = self.waits()
        self.wait_tp += int((tw & pw).sum()); self.wait_fp += int((~tw & pw).sum()); self.wait_fn += int((tw & ~pw).sum())

    def pred_positions(self):
        return self.env.positions(self.pred[0]), self.env.flags(self.pred[0])

    def int_pred(self, vec):
        return np.clip(np.round(self.env.positions(vec)), 0, self.env.n - 1).astype(int)

    def errors(self):
        pos, fl = self.pred_positions()
        tp = np.concatenate([self.true.ego[None], self.true.pos]).astype(float)
        ok_pos = (self.int_pred(self.pred[0]) == tp).all(-1)
        ok_flag = (fl > 0.5) == (self.true.flag > 0.5)
        if self.env.extra_channels:   # 현실성 규칙의 추가 상태(축, 남은 적재, 출발 준비)도 맞아야 맞은 것
            true_vec = self.env.encode_dynamic(self.true)
            ok_pos = ok_pos & (self.env.extras_int(self.pred[0]) == self.env.extras_int(true_vec)).all(-1)
        mae = float(np.abs(pos - tp).mean())
        return {"mae": mae, "ok": ok_pos, "ok_flag": ok_flag, "full": bool(ok_pos.all() and ok_flag.all())}

    def waits(self):
        """이번 step에 대기한 다른 AGV: 실제, 예측."""
        if self.k == 0 or not self.env.K:
            return np.zeros(self.env.K, bool), np.zeros(self.env.K, bool)
        t = self.env.stop_reasons(self.prev_true, self.true)["wait"]
        p = self.env.stop_reasons(self.pred_view(self.prev_pred), self.pred_view())["wait"]
        return t, p


class Viewer:
    def __init__(self, sess, model_path, headless=False, run_dirs=None, base_seed=12345):
        self.s = sess
        n = sess.env.n
        self.gw = n * CELL
        self.W = PAD * 3 + self.gw * 2
        self.H = TOP + self.gw + 290
        self.screen = pygame.Surface((self.W, self.H)) if headless else pygame.display.set_mode((self.W, self.H))
        if not headless:
            pygame.display.set_caption("다중 AGV 창고 World Model 시뮬레이터")
        name = pygame.font.match_font(["malgungothic", "malgun gothic", "nanumgothic", "applegothic"])
        self.f = pygame.font.Font(name, 15); self.fb = pygame.font.Font(name, 17)
        self.fs = pygame.font.Font(name, 13); self.ft = pygame.font.Font(name, 12)
        self.model_path = model_path
        self.run_dirs = run_dirs or {}
        self.base_seed = base_seed
        self.notice = ""
        self.auto, self.manual = False, False
        self.paper = False  # True면 판 안의 글자(번호·정거장 이름·제목)를 그리지 않는다(논문 그림용)

    def text(self, s, pos, font=None, color=None, center=False):
        img = (font or self.f).render(s, True, color or COL["text"])
        if center:
            pos = (pos[0] - img.get_width() / 2, pos[1] - img.get_height() / 2)
        self.screen.blit(img, pos)

    def cc(self, ox, rc):
        return float(ox + rc[1] * CELL + CELL / 2), float(TOP + rc[0] * CELL + CELL / 2)

    def draw_floor(self, ox, title, sub, task):
        env, s = self.s.env, self.s
        pygame.draw.rect(self.screen, COL["panel"], (ox, TOP, self.gw, self.gw))
        for (r, c), (dr, dc) in env.lanes.items():
            x, y = self.cc(ox, (r, c))
            pygame.draw.polygon(self.screen, COL["lane"], [(x - 6, y - 6 * dr), (x + 6, y - 6 * dr), (x, y + 7 * dr)])
        for r, c in zip(*np.nonzero(env.shelves)):
            pygame.draw.rect(self.screen, COL["shelf"], (ox + c * CELL, TOP + r * CELL, CELL, CELL))
        for i in range(env.K):  # 정거장: 현재 목표는 진하게
            col = AGV_COLORS[i % len(AGV_COLORS)]
            for j, st in enumerate((s.true.st_a[i], s.true.st_b[i])):
                x, y = self.cc(ox, st)
                active = (s.true.flag[i] == j)
                pygame.draw.rect(self.screen, col, (x - 15, y - 15, 30, 30), 3 if active else 1)
                if not self.paper:
                    self.text(f"{i + 1}{'AB'[j]}", (x - 13, y + 3), self.ft, col)
        if not self.paper:  # ego 정거장(정책이 쓰는 작업): 지금 목표는 진하게
            for j, st in enumerate(task.st):
                x, y = self.cc(ox, st)
                pygame.draw.rect(self.screen, COL["ego"], (x - 17, y - 17, 34, 34), 3 if task.flag == j else 1)
                self.text(f"E{'AB'[j]}", (x - 15, y + 3), self.ft, COL["ego"])
        for k in range(env.n + 1):
            pygame.draw.line(self.screen, COL["grid"], (ox, TOP + k * CELL), (ox + self.gw, TOP + k * CELL))
            pygame.draw.line(self.screen, COL["grid"], (ox + k * CELL, TOP), (ox + k * CELL, TOP + self.gw))
        pygame.draw.rect(self.screen, COL["sub"], (ox, TOP, self.gw, self.gw), 1)
        if not self.paper:
            self.text(title, (ox, TOP - 46), self.fb)
            self.text(sub, (ox, TOP - 23), self.fs, COL["sub"])

    def draw_agv(self, ox, rc, label, color, fill=True, bad=False, wait=False, axis=None, loaded=False, dwell=0):
        """axis: 주행 축(0 세로, 1 가로)이면 원을 가로지르는 막대, loaded: 짐을 실어 저속이면 검은 테두리,
        dwell: 남은 적재 step이 있으면 위에 숫자."""
        x, y = self.cc(ox, rc)
        r = CELL * 0.33
        if axis is not None and fill:
            L = r + 5
            a, b = ((x, y - L), (x, y + L)) if axis == 0 else ((x - L, y), (x + L, y))
            pygame.draw.line(self.screen, (60, 60, 60), a, b, 4)
        if fill:
            pygame.draw.circle(self.screen, color, (x, y), r)
            if not self.paper:
                self.text(label, (x, y), self.fs, (255, 255, 255), center=True)
        else:
            pygame.draw.circle(self.screen, color, (x, y), r + 2, 2)
        if loaded and fill:
            pygame.draw.circle(self.screen, (25, 25, 25), (x, y), r, 3)
        if dwell and fill and not self.paper:
            self.text(f"적{dwell}", (x + 4, y - r - 12), self.ft, (25, 25, 25))
        if wait:
            pygame.draw.circle(self.screen, COL["wait"], (x, y), r + 5, 3)
        if bad:
            pygame.draw.rect(self.screen, COL["bad"], (x - r - 7, y - r - 7, 2 * r + 14, 2 * r + 14), 3)

    def draw_chart(self, x0, y0, w, h):
        hist = self.s.history
        pygame.draw.rect(self.screen, COL["panel"], (x0, y0, w, h))
        pygame.draw.rect(self.screen, COL["grid"], (x0, y0, w, h), 1)
        ymax = max(1.0, max(hist) * 1.15)
        self.text("좌표 MAE(칸)", (x0 + 6, y0 + 4), self.fs, COL["sub"])
        self.text(f"{ymax:.1f}", (x0 - 26, y0), self.fs, COL["sub"]); self.text("0", (x0 - 14, y0 + h - 16), self.fs, COL["sub"])
        span = max(10, len(hist) - 1)
        pts = [(x0 + w * i / span, y0 + h - h * v / ymax) for i, v in enumerate(hist)]
        if len(pts) > 1:
            pygame.draw.lines(self.screen, COL["line"], False, pts, 2)
        if self.s.first_err is not None and self.s.first_err < len(pts):
            px = pts[self.s.first_err][0]
            pygame.draw.line(self.screen, COL["bad"], (px, y0), (px, y0 + h), 1)
            self.text("첫 오류", (px + 3, y0 + h - 18), self.fs, COL["bad"])

    def render(self):
        s, env = self.s, self.s.env
        self.screen.fill(COL["bg"])
        lx, rx = PAD, PAD * 2 + self.gw
        err = s.errors()
        tw, pw = s.waits()
        self.draw_floor(lx, "실제 창고", "환경 규칙으로 계산한 상태(노란 테두리 = 대기)", s.task_r)
        self.draw_floor(rx, f"World Model 예측  [{'일치' if err['full'] else '불일치'}]",
                        "모델 출력(연속 좌표), 윤곽선 = 실제 위치, 빨간 테두리 = 틀림", s.task_w)
        if not err["full"]:
            pygame.draw.rect(self.screen, COL["bad"], (rx - 2, TOP - 2, self.gw + 4, self.gw + 4), 2)
        tv, pv = s.true, s.pred_view()
        for i in range(env.K):
            self.draw_agv(lx, tv.pos[i], str(i + 1), AGV_COLORS[i % len(AGV_COLORS)], wait=bool(tw[i]),
                          **self.status(tv, 1 + i))
        self.draw_agv(lx, tv.ego, "E", COL["ego"], **self.status(tv, 0))
        pos, fl = s.pred_positions()
        for i in range(env.K):
            self.draw_agv(rx, s.true.pos[i], "", AGV_COLORS[i % len(AGV_COLORS)], fill=False)
        self.draw_agv(rx, s.true.ego, "", COL["ego"], fill=False)
        for i in range(env.K):
            self.draw_agv(rx, pos[1 + i], str(i + 1), AGV_COLORS[i % len(AGV_COLORS)],
                          bad=not (err["ok"][1 + i] and err["ok_flag"][i]), wait=bool(pw[i]), **self.status(pv, 1 + i))
        self.draw_agv(rx, pos[0], "E", COL["ego"], bad=not err["ok"][0], **self.status(pv, 0))
        y = TOP + self.gw + 12
        if self.manual:
            mode = "수동(↑↓←→, S=정지)"
        else:
            mode = f"정책 {POLICY_KO[s.policy]}" + ("  자동 재생 중" if self.auto else "")
        judge = "정책 평가(예측 쪽 ego가 예측 상태를 보고 판단)" if s.closed and not self.manual else "같은 행동 재생"
        act = "-" if s.last_action is None else f"{ACTION_KO[s.last_action]}({ACTION_NAMES[s.last_action]})"
        if s.closed and s.last_action_w is not None and s.last_action_w != s.last_action:
            act += f" / 예측 쪽 {ACTION_KO[s.last_action_w]}"
        self.text(f"step {s.k}   AGV {env.K + 1}대   {mode}   판단: {judge}   ego 행동 {act}", (PAD, y), self.fb)
        ev = ", ".join(s.last_events) if s.last_events else "없음"
        self.text(f"이번 step 사건: {ev}", (PAD, y + 25), self.f)
        fe = "-" if s.first_err is None else f"{s.first_err}"
        tn, pn = int(tw.sum()), int(pw.sum())
        match = f"{100 * np.mean(s.matches):.0f}%" if s.matches else "-"
        p = f"{s.wait_tp / (s.wait_tp + s.wait_fp):.2f}" if s.wait_tp + s.wait_fp else "-"
        r = f"{s.wait_tp / (s.wait_tp + s.wait_fn):.2f}" if s.wait_tp + s.wait_fn else "-"
        self.text(f"좌표 MAE {err['mae']:.3f}   첫 오류 step {fe}   누적 전체 일치 {match}   "
                  f"대기 AGV 수: 실제 {tn} / 예측 {pn}   대기 예측 정밀도 {p} 재현율 {r}",
                  (PAD, y + 48), self.f, COL["bad"] if not err["full"] else COL["text"])
        cr, cw = s.cnt_r, s.cnt_w
        self.text(f"성적(실제 / 예측):  ego 도착 {cr['ego_trips']} / {cw['ego_trips']}   "
                  f"다른 AGV 대기 합계 {cr['agv_waits']} / {cw['agv_waits']}   ego 막힘 {cr['ego_blocked']} / {cw['ego_blocked']}   "
                  f"다른 AGV 도착 {cr['agv_trips']} / {cw['agv_trips']}", (PAD, y + 72), self.fb)
        self.text("Space 자동재생  → 한 step  P 정책  C 판단 방식  M 수동  2/4/6 AGV 대수  "
                  "Y 재동기화  R 처음부터  N 새 초기상태  G 저장  Esc 종료", (PAD, y + 100), self.fs, COL["sub"])
        self.text(f"모델: {self.model_label()}" + (f"    {self.notice}" if self.notice else ""), (PAD, y + 118),
                  self.fs, COL["sub"])
        self.draw_chart(PAD + 30, y + 142, self.W - 2 * PAD - 30, 96)

    def status(self, st, g):
        """현실성 규칙의 상태 표시값(규칙이 꺼져 있으면 빈 값). g = 0이 ego, 1부터 다른 AGV."""
        env = self.s.env
        out = {}
        if env.rotation:
            out["axis"] = int(st.axis[g])
        if g and env.slow:
            out["loaded"] = bool(st.flag[g - 1])
        if g and env.dwell:
            out["dwell"] = int(st.dwell[g - 1])
        return out

    def model_label(self):
        p = Path(str(self.model_path))
        env = self.s.env
        if hasattr(sys, "_MEIPASS") and str(p).startswith(sys._MEIPASS):
            return f"내장 모델({p.stem}, AGV {env.K + 1}대, {env.n}×{env.n} 창고{self.rules_label()})"
        return str(p) + self.rules_label()

    def rules_label(self):
        env = self.s.env
        r = ([f"적재 {env.dwell} step"] if env.dwell else []) + (["회전"] if env.rotation else []) + \
            (["짐 실으면 절반 속도"] if env.slow else [])
        return f", 현실성 규칙: {', '.join(r)}" if r else ""

    def random_step(self):
        """균등 무작위 행동 한 step(세션 난수 사용, 논문 그림 재현용)."""
        self.s.step(int(self.s.rng.integers(0, NUM_ACTIONS)))

    def switch_agvs(self, n):
        d = self.run_dirs.get(n)
        if d is None:
            self.notice = f"AGV {n}대 모델이 없습니다"
            return
        env, model, path = load_model(d, 0)
        self.s = Session(env, model, np.random.default_rng(self.base_seed), policy=self.s.policy, closed=self.s.closed)
        self.model_path = path
        self.notice = f"AGV {n}대 모델로 바꿨습니다"

    def run(self, fps=4):
        clock = pygame.time.Clock()
        shot = 0
        while True:
            for e in pygame.event.get():
                if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                    return
                if e.type != pygame.KEYDOWN:
                    continue
                if e.key == pygame.K_SPACE and not self.manual:
                    self.auto = not self.auto
                elif e.key == pygame.K_m:
                    self.manual, self.auto = not self.manual, False
                elif self.manual and e.key in KEY_ACTION:
                    self.s.step(KEY_ACTION[e.key])
                elif not self.manual and e.key in (pygame.K_RIGHT, pygame.K_PERIOD):
                    self.s.step()
                elif e.key == pygame.K_p:
                    i = POLICY_NAMES.index(self.s.policy)
                    self.s.policy = POLICY_NAMES[(i + 1) % len(POLICY_NAMES)]
                    self.s.reset()
                    self.notice = f"정책을 {POLICY_KO[self.s.policy]}(으)로 바꾸고 처음부터 시작"
                elif e.key == pygame.K_c:
                    self.s.closed = not self.s.closed
                    self.s.reset()
                    self.notice = "정책 평가 모드" if self.s.closed else "같은 행동 재생 모드"
                elif e.key in KEY_AGVS:
                    self.switch_agvs(KEY_AGVS[e.key])
                elif e.key == pygame.K_y:
                    self.s.resync()
                elif e.key == pygame.K_r:
                    self.s.reset()
                elif e.key == pygame.K_n:
                    self.s.new_start()
                elif e.key == pygame.K_g:
                    shot += 1
                    path = Path.cwd() / f"warehouse_capture_{shot}.png"
                    pygame.image.save(self.screen, str(path))
                    self.notice = f"저장: {path.name}"
            if self.auto:
                self.s.step()
            self.render()
            pygame.display.flip()
            clock.tick(fps if self.auto else 30)


def find_run_dirs(current):
    """AGV 대수별 모델 폴더. 실행 파일이면 내장 model/agv*, 아니면 current와 같은 부모에서
    이름의 끝 숫자만 다른 폴더(예: whr_agv4 → whr_agv2, whr_agv6)."""
    import re
    dirs = {}
    cur = Path(current)
    for n in (2, 4, 6):
        if hasattr(sys, "_MEIPASS"):
            d = resource(f"model/agv{n}")
        else:
            d = cur.parent / re.sub(r"\d+$", str(n), cur.name)
        cfg = d / "config.json"
        if cfg.exists() and json.loads(cfg.read_text(encoding="utf-8"))["env"]["num_agvs"] == n:
            dirs[n] = d
    return dirs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None, help="config.json과 학습된 모델(.pt 또는 .npz)이 있는 폴더")
    ap.add_argument("--model-seed", type=int, default=0)
    ap.add_argument("--kind", choices=["agent", "mlp"], help="모델 종류(기본: agent가 있으면 agent)")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--fps", type=int, default=4)
    ap.add_argument("--policy", choices=POLICY_NAMES, default="random")
    ap.add_argument("--closed", action="store_true", help="정책 평가 모드로 시작")
    ap.add_argument("--agvs", type=int, choices=[2, 4, 6], help="AGV 대수(--run 대신 그 대수의 모델 폴더를 쓴다)")
    ap.add_argument("--screenshot")
    ap.add_argument("--steps", type=int, default=5)
    args = ap.parse_args()
    run = args.run or str(resource("model/agv4"))
    if args.agvs:
        dirs = find_run_dirs(run)
        if args.agvs not in dirs:
            raise SystemExit(f"AGV {args.agvs}대 모델이 없습니다")
        run = str(dirs[args.agvs])
    env, model, path = load_model(run, args.model_seed, args.kind)
    sess = Session(env, model, np.random.default_rng(args.seed), policy=args.policy, closed=args.closed)
    if args.screenshot:
        import os
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        pygame.init()
        v = Viewer(sess, path, headless=True)
        for _ in range(args.steps):
            if args.policy == "random" and not args.closed:
                v.random_step()
            else:
                sess.step()
        v.render()
        pygame.image.save(v.screen, args.screenshot)
        print("saved", args.screenshot)
        return
    pygame.init()
    Viewer(sess, path, run_dirs=find_run_dirs(run), base_seed=args.seed).run(args.fps)
    pygame.quit()


if __name__ == "__main__":
    main()

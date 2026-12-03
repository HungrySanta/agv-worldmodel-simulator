"""창고 논문용 그림(2단 편집의 한 단 폭)을 만든다.

사용: python paper_figs_wh.py → results/paper_wh/fig*.png
  fig1_arch.png    시뮬레이터 구조
  fig2_screen.png  시뮬레이터 화면(실제·예측 두 판만 잘라 냄)
  fig3_horizon.png AGV 수별 step-전체 일치율(AGV 단위 모델 대 상호작용 무시 규칙)
"""
import csv
import os
from pathlib import Path

import numpy as np
from wm import viz  # 한글 글꼴 설정
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({"font.size": 10, "legend.fontsize": 10})
OUT = Path("results/paper_wh")
W = 3.5


def fig_arch():
    """2줄 배치, 글자 10pt 이상(양식: 9pt 이하 금지). 그림 폭 W 인치 = 논문에 넣는 폭."""
    fig, ax = plt.subplots(figsize=(W, 2.45))
    ax.set_xlim(0, 10); ax.set_ylim(0, 7.0); ax.axis("off")
    def box(x, y, w, h, t, fc="#e8f0fc", ec="#2a6fdb"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04", fc=fc, ec=ec, lw=0.9))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=10, linespacing=1.15)
    arrow = lambda a, b: ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="->", lw=0.9))
    box(0.0, 5.0, 2.9, 1.7, "설정 파일"); box(3.55, 5.0, 2.9, 1.7, "창고 환경\n(정답 규칙)"); box(7.1, 5.0, 2.9, 1.7, "데이터\n생성")
    box(7.1, 2.6, 2.9, 1.7, "모델 학습"); box(3.55, 2.6, 2.9, 1.7, "재귀 예측")
    box(0.0, 0.1, 10.0, 1.8, "평가·진단(실제 시뮬레이션과 대조)\n사건별 정확도, 정체 예측, 첫 오류", fc="#fdeee9", ec="#e0553d")
    arrow((2.95, 5.85), (3.5, 5.85)); arrow((6.5, 5.85), (7.05, 5.85)); arrow((8.55, 4.95), (8.55, 4.35))
    arrow((7.05, 3.45), (6.5, 3.45)); arrow((5.0, 2.55), (5.0, 1.95))
    fig.savefig(OUT / "fig1_arch.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig_screen(run="results/wh_agv4", seed=33, steps=12, name="fig2_screen.png"):
    """viewer_warehouse 화면을 그려 두 판(실제·예측)과 제목 줄만 잘라 저장한다."""
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import pygame
    import viewer_warehouse as vw
    env, model, path = vw.load_model(run, 0, "agent")
    sess = vw.Session(env, model, np.random.default_rng(seed))
    pygame.init()
    v = vw.Viewer(sess, path, headless=True)
    v.paper = True
    for _ in range(steps):
        v.random_step()
    v.render()
    crop = v.screen.subsurface((vw.PAD - 4, vw.TOP - 4, v.W - 2 * vw.PAD + 8, v.gw + 8))
    pygame.image.save(crop, str(OUT / name))
    err = sess.errors(); tw, pw = sess.waits()
    print(f"fig2: step {sess.k}, MAE {err['mae']:.3f}, full {err['full']}, 실제 대기 {int(tw.sum())}, 예측 대기 {int(pw.sum())}, 사건 {sess.last_events}")


def load(run, model):
    rows = [r for r in csv.DictReader(open(Path("results") / run / "metrics.csv", encoding="utf-8")) if r["model"] == model]
    seeds = sorted({r["seed"] for r in rows})
    return np.array([[float(r["match_full"]) for r in rows if r["seed"] == s] for s in seeds])


def fig_horizon():
    """색 = AGV 수, 실선 = AGV 단위 모델, 점선 = 상호작용 무시 규칙(설명은 캡션). 글자 10pt."""
    from matplotlib.lines import Line2D
    fig, ax = plt.subplots(figsize=(W, 2.35))
    cols = {2: "#2a6fdb", 4: "#2e9e5a", 6: "#e0553d"}
    for n in (2, 4, 6):
        for model, ls in (("agent", "-"), ("freeflow", "--")):
            a = load(f"wh_agv{n}", model)
            ks = np.arange(1, a.shape[1] + 1)
            mu, sd = a.mean(0), a.std(0, ddof=1)
            ax.plot(ks, mu, ls, color=cols[n], lw=1.6)
            ax.fill_between(ks, mu - sd, mu + sd, color=cols[n], alpha=0.15, lw=0)
    ax.set_xlabel("예측 step"); ax.set_ylabel("전체 일치율"); ax.set_ylim(0, 1.0); ax.set_xticks([1, 2, 4, 6, 8, 10])
    ax.grid(alpha=0.3)
    hs = [Line2D([0], [0], color=cols[n], lw=2) for n in (2, 4, 6)]
    ax.legend(hs, ["2대", "4대", "6대"], frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.3), fontsize=10, handlelength=1.4, columnspacing=1.2)
    fig.tight_layout(pad=0.2)
    fig.savefig(OUT / "fig3_horizon.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_arch(); fig_horizon(); fig_screen()
    print("saved", sorted(p.name for p in OUT.glob("*.png")))

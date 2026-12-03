"""Matplotlib 시각화: Horizon-오차 곡선, 실제·예측 상태 비교."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

COLORS = {"mlp": "#2a6fdb", "copy": "#9a9a9a", "freeflow": "#e08a1e"}
LABELS = {"mlp": "MLP World Model", "copy": "Copy baseline", "freeflow": "상호작용 무시 규칙"}


def plot_horizon_curves(summary, path, horizons):
    """summary: {model: {metric: (mean[H], std[H])}}. 좌: MAE, 우: 상태 일치율."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for model, d in summary.items():
        ks = np.arange(1, len(d["mae_all"][0]) + 1)
        c = COLORS.get(model, None)
        for ax, key in ((axes[0], "mae_all"), (axes[1], "match_full")):
            mu, sd = d[key]
            ax.plot(ks, mu, color=c, label=LABELS.get(model, model), lw=2)
            ax.fill_between(ks, mu - sd, mu + sd, color=c, alpha=0.2, lw=0)
            ax.scatter(horizons, mu[np.array(horizons) - 1], color=c, s=20, zorder=3)
    axes[0].set_ylabel("좌표 MAE (칸)")
    axes[1].set_ylabel("상태 일치율 (전체 일치)")
    axes[1].set_ylim(0, 1.02)
    for ax in axes:
        ax.set_xlabel("예측 step (Horizon)")
        ax.set_xticks(range(1, len(ks) + 1))
        ax.grid(alpha=0.3)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _draw(ax, obstacles, goal, agent, movers, n, title, ms=60):
    ax.set_xlim(-0.5, n - 0.5); ax.set_ylim(n - 0.5, -0.5)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
    for r, c in zip(*np.nonzero(obstacles)):
        ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, color="#444444"))
    ax.add_patch(plt.Rectangle((goal[1] - 0.5, goal[0] - 0.5), 1, 1, color="#7fd17f"))
    ax.scatter(agent[1], agent[0], s=ms, c="#2a6fdb", marker="o", zorder=3)
    ax.scatter(movers[:, 1], movers[:, 0], s=ms, c="#e0553d", marker="s", zorder=3)
    for k in range(n + 1):
        ax.axhline(k - 0.5, color="#dddddd", lw=0.5); ax.axvline(k - 0.5, color="#dddddd", lw=0.5)
    ax.set_title(title)


def plot_trajectory(pred, true, static, n, m, path, steps=(0, 1, 3, 5, 10), figsize=None, ms=60, compact=False):
    """한 시작 상태의 실제(위) 대 예측(아래). 예측 좌표는 연속값 그대로 찍는다."""
    goal = static[:2] * (n - 1)
    obstacles = static[2:].reshape(n, n) > 0.5
    fig, axes = plt.subplots(2, len(steps), figsize=figsize or (2.0 * len(steps), 4.3))
    for j, k in enumerate(steps):
        for i, (vec, name) in enumerate(((true[k], "실제"), (pred[k], "예측"))):
            agent = vec[:2] * (n - 1)
            movers = vec[2:2 + 2 * m].reshape(m, 2) * (n - 1)
            err = ""
            if i == 1:
                e = np.abs(np.concatenate([agent, movers.ravel()]) - true[k][:2 + 2 * m] * (n - 1)).mean()
                err = f"\nMAE {e:.2f}" if compact else f" (MAE {e:.2f})"
            _draw(axes[i, j], obstacles, goal, agent, movers, n, f"{name} t+{k}{err}", ms)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)

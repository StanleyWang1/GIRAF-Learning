"""Build the rollout figure: boom standoffs on top, success rates of DP-Full and DP-Angles below.

Run with: uv run --with matplotlib python scripts/fig_rollout.py
Success counts are Table II of the paper (20 trials per cell). The boom row is a
placeholder until the boom illustration exists; drop it in via BOOM_IMAGE.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import transforms
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from fig_style import GRID, INK, MUTED, TASK_COLORS, apply, bold  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notes" / "figures" / "fig_rollout"
BOOM_IMAGE = ROOT / "notes" / "figures" / "boom_standoffs.png"  # TODO: illustration not made yet

TRIALS = 20
TRAIN_STANDOFF = 0  # index of the only standoff used for demonstrations
TASKS = list(TASK_COLORS)  # Ring Over Peg, Cable Stringing, Whiteboard Drawing
AVG_LABEL = "Average"
AVG_COLOR = "#4A4A4A"
TRAIN_LABEL = "Training data length"

# Successes out of TRIALS per standoff, in TASKS order. None marks an unevaluated cell.
POLICIES = {
    "DP-Full": [[19, 20, 20], [0, 1, 0], None],
    "DP-Angles": [[19, 18, 19], [17, 11, 16], [14, 17, 13]],
}

FIG_W = 3.5  # IEEE single-column width in inches
PNG_WIDTH_PX = 1000
MARGIN_L, MARGIN_R = 0.92, 0.06
PLOT_W = FIG_W - MARGIN_L - MARGIN_R
BOOM_H = 1.0
BOOM_GAP = 0.22  # room for the training-length label above the dashed box
ROW_H = 0.82
ROW_GAP = 0.18
LEGEND_H = 0.22
LEGEND_GAP = 0.08
MARGIN_T, MARGIN_B = 0.04, 0.04
BAR_W = 0.22
BAR_GAP = 0.03
DIAMOND_PT = 5
LABEL_PT = 6
TRAIN_EDGE = "#6E4B9E"
NO_DATA = "#E6E6E6"

apply()


def ax_at(fig, y0, h, x0=MARGIN_L, w=PLOT_W):
    """Add axes at inch coordinates."""
    fh = fig.get_figheight()
    return fig.add_axes([x0 / FIG_W, y0 / fh, w / FIG_W, h / fh])


def add_boom(fig, y0):
    """Boom illustration row: the real image if present, otherwise a labeled placeholder."""
    ax = ax_at(fig, y0, BOOM_H)
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 1)
    ax.axis("off")
    if BOOM_IMAGE.exists():
        ax.imshow(plt.imread(BOOM_IMAGE), extent=(0, 3, 0, 1), aspect="auto")
        return
    ax.add_patch(Rectangle((0.02, 0.05), 2.96, 0.9, facecolor="none", edgecolor=MUTED,
                           linestyle=(0, (4, 3)), linewidth=0.7))


def dodge_diamond(ax, label_bottom, avg):
    """Vertical point offset that moves a value label just clear of the average diamond, or zero."""
    to_pt = lambda y: ax.transData.transform((0, y))[1] * 72 / ax.figure.dpi
    lo, hi = to_pt(label_bottom), to_pt(label_bottom) + LABEL_PT
    half = DIAMOND_PT / 2 + 1
    up, down = to_pt(avg) + half - lo, to_pt(avg) - half - hi
    if up <= 0 or down >= 0:
        return 0.0
    return up if up < -down else down


def add_bars(fig, y0, name, counts):
    """One policy row: task bars plus their average per standoff, greyed box where no data exists."""
    fig.text(0.03 / FIG_W, (y0 + ROW_H / 2) / fig.get_figheight(), name,
             fontsize=8.5, color=INK, va="center", ha="left", path_effects=bold(INK))
    ax = ax_at(fig, y0, ROW_H)
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 115)  # headroom for value labels above 100 % bars

    ax.set_yticks([0, 50, 100])
    ax.set_yticklabels(["0", "50", "100 %"])
    ax.set_xticks([])
    ax.grid(axis="y", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.figure.canvas.draw()
    for label in ax.get_yticklabels():
        label.set_color(INK)
        label.set_path_effects(bold(INK, 0.4))
    offsets = (np.arange(len(TASKS)) - 1) * (BAR_W + BAR_GAP)
    avg_x, avg_y = [], []
    for i, cell in enumerate(counts):
        center = i + 0.5
        if cell is None:
            ax.add_patch(Rectangle((center - 0.45, 0), 0.9, 115, facecolor=NO_DATA, edgecolor="none", zorder=1))
            continue
        avg = 100 * sum(cell) / (TRIALS * len(cell))
        for task, n, dx in zip(TASKS, cell, offsets):
            rate = 100 * n / TRIALS
            color = TASK_COLORS[task]
            ax.bar(center + dx, rate, BAR_W, color=color, linewidth=0, zorder=2)
            lift = dodge_diamond(ax, rate + 3, avg) if dx == 0 else 0.0
            tr = transforms.offset_copy(ax.transData, fig=fig, y=lift, units="points")
            ax.text(center + dx, rate + 3, f"{rate:.0f}", ha="center", va="bottom", fontsize=LABEL_PT, color=color,
                    transform=tr, path_effects=[*bold("white", 1.6), *bold(color, 0.3)], zorder=5)
        avg_x.append(center)
        avg_y.append(avg)
    ax.plot(avg_x, avg_y, color=AVG_COLOR, linewidth=1.0, marker="D", markersize=DIAMOND_PT,
            markeredgecolor="white", markeredgewidth=0.8, zorder=4, clip_on=False)


def add_training_box(fig, y_bottom, y_top):
    """Dashed box around both 1 m groups, labeled in its top-left corner."""
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, FIG_W)
    ax.set_ylim(0, fig.get_figheight())
    ax.axis("off")
    x0 = MARGIN_L + (TRAIN_STANDOFF + 0.03) * PLOT_W / 3
    w = 0.94 * PLOT_W / 3
    ax.add_patch(Rectangle((x0, y_bottom), w, y_top - y_bottom, facecolor="none", edgecolor=TRAIN_EDGE,
                           linewidth=0.9, linestyle=(0, (4, 2.5)), zorder=5))
    ax.text(x0, y_top + 0.03, TRAIN_LABEL, ha="left", va="bottom", fontsize=6.5, color=TRAIN_EDGE,
            path_effects=bold(TRAIN_EDGE, 0.3), zorder=6)


def add_legend(fig, y0):
    """Task color legend centered under the bar rows."""
    ax = ax_at(fig, y0, LEGEND_H, x0=0.05, w=FIG_W - 0.1)
    ax.axis("off")
    handles = [Patch(facecolor=c, edgecolor="none", label=t) for t, c in TASK_COLORS.items()]
    handles.append(Line2D([], [], color=AVG_COLOR, linewidth=1.0, marker="D", markersize=4.5,
                          markeredgecolor="white", markeredgewidth=0.8, label=AVG_LABEL))
    ax.legend(handles=handles, loc="center", ncol=4, frameon=False, fontsize=6.5,
              handlelength=0.9, handleheight=0.9, columnspacing=0.9, handletextpad=0.4)


def main():
    """Render the figure to PDF and PNG."""
    fig_h = MARGIN_B + LEGEND_H + LEGEND_GAP + 2 * ROW_H + ROW_GAP + BOOM_GAP + BOOM_H + MARGIN_T
    fig = plt.figure(figsize=(FIG_W, fig_h))
    y = fig_h - MARGIN_T - BOOM_H
    add_boom(fig, y)
    y -= BOOM_GAP
    box_top = y + 0.04  # box stands just proud of the first row's headroom
    for k, (name, counts) in enumerate(POLICIES.items()):
        y -= ROW_H + (ROW_GAP if k else 0)
        add_bars(fig, y, name, counts)
    add_training_box(fig, y, box_top)
    add_legend(fig, MARGIN_B)
    fig.savefig(OUT.with_suffix(".pdf"))
    fig.savefig(OUT.with_suffix(".png"), dpi=PNG_WIDTH_PX / FIG_W)
    print("wrote", OUT.with_suffix(".pdf"), OUT.with_suffix(".png"))


if __name__ == "__main__":
    main()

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
from matplotlib.patches import Patch, Rectangle

from fig_style import GRID, INK, MUTED, TASK_COLORS, apply, bold  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notes" / "figures" / "fig_rollout"
BOOM_IMAGE = ROOT / "notes" / "figures" / "boom_standoffs.png"  # TODO: illustration not made yet

TRIALS = 20
STANDOFFS = ["1 m", "1.5 m", "2 m"]
TRAIN_STANDOFF = 0  # index of the only standoff used for demonstrations
TASKS = list(TASK_COLORS)  # Ring Over Peg, Cable Stringing, Whiteboard Drawing
AVG_LABEL = "Average"
AVG_COLOR = "#4A4A4A"

# Successes out of TRIALS per standoff, in TASKS order. None marks an unevaluated cell.
POLICIES = {
    "DP-Full": [[19, 20, 20], [0, 1, 0], None],
    "DP-Angles": [[19, 18, 19], [17, 11, 16], [14, 17, 13]],
}

FIG_W = 3.5  # IEEE single-column width in inches
MARGIN_L, MARGIN_R = 0.42, 0.06
PLOT_W = FIG_W - MARGIN_L - MARGIN_R
BOOM_H = 1.0
HEADER_H = 0.24
TITLE_H = 0.17
ROW_H = 0.82
ROW_GAP = 0.08
LEGEND_H = 0.22
LEGEND_GAP = 0.08
MARGIN_T, MARGIN_B = 0.04, 0.04
BAR_W = 0.18
BAR_GAP = 0.025
TRAIN_EDGE = "#6E4B9E"
TRAIN_HATCH = "#DDD3EE"
NO_DATA = "#E6E6E6"

apply()
plt.rcParams["hatch.linewidth"] = 0.4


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


def add_header(fig, y0):
    """Standoff labels above the bar rows."""
    ax = ax_at(fig, y0, HEADER_H)
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 1)
    ax.axis("off")
    for i, label in enumerate(STANDOFFS):
        ax.text(i + 0.5, 0.5, label, ha="center", va="center", fontsize=8, color=INK, path_effects=bold(INK))


def add_bars(fig, y0, name, counts):
    """One policy row: task bars plus their average per standoff, greyed box where no data exists."""
    fig.text(MARGIN_L / FIG_W, (y0 + ROW_H + 0.04) / fig.get_figheight(), name,
             fontsize=8.5, color=INK, va="bottom", ha="left", path_effects=bold(INK))
    ax = ax_at(fig, y0, ROW_H)
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 115)  # headroom for value labels above 100 % bars
    frame = dict(xy=(TRAIN_STANDOFF + 0.03, 0), width=0.94, height=115, facecolor="none", clip_on=False)
    ax.add_patch(Rectangle(**frame, edgecolor=TRAIN_HATCH, linewidth=0, hatch="xx", zorder=0))
    ax.add_patch(Rectangle(**frame, edgecolor=TRAIN_EDGE, linewidth=1.0, zorder=3))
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
    series = len(TASKS) + 1
    offsets = (np.arange(series) - (series - 1) / 2) * (BAR_W + BAR_GAP)
    for i, cell in enumerate(counts):
        center = i + 0.5
        if cell is None:
            ax.add_patch(Rectangle((center - 0.45, 0), 0.9, 115, facecolor=NO_DATA, edgecolor="none", zorder=1))
            continue
        rates = [100 * n / TRIALS for n in cell] + [100 * sum(cell) / (TRIALS * len(cell))]
        colors = [TASK_COLORS[task] for task in TASKS] + [AVG_COLOR]
        for rate, color, dx in zip(rates, colors, offsets):
            ax.bar(center + dx, rate, BAR_W, color=color, linewidth=0, zorder=2)
            ax.text(center + dx, rate + 3, f"{rate:.0f}", ha="center", va="bottom", fontsize=6, color=color,
                    path_effects=bold(color, 0.3))


def add_legend(fig, y0):
    """Task color legend centered under the bar rows."""
    ax = ax_at(fig, y0, LEGEND_H)
    ax.axis("off")
    handles = [Patch(facecolor=c, edgecolor="none", label=t) for t, c in TASK_COLORS.items()]
    handles.append(Patch(facecolor=AVG_COLOR, edgecolor="none", label=AVG_LABEL))
    ax.legend(handles=handles, loc="center", ncol=4, frameon=False, fontsize=6.5,
              handlelength=0.9, handleheight=0.9, columnspacing=0.9, handletextpad=0.4)


def main():
    """Render the figure to PDF and PNG."""
    fig_h = MARGIN_B + LEGEND_H + LEGEND_GAP + 2 * (TITLE_H + ROW_H) + ROW_GAP + HEADER_H + BOOM_H + MARGIN_T
    fig = plt.figure(figsize=(FIG_W, fig_h))
    y = fig_h - MARGIN_T - BOOM_H
    add_boom(fig, y)
    y -= HEADER_H
    add_header(fig, y)
    for k, (name, counts) in enumerate(POLICIES.items()):
        y -= TITLE_H + ROW_H + (ROW_GAP if k else 0)
        add_bars(fig, y, name, counts)
    add_legend(fig, MARGIN_B)
    fig.savefig(OUT.with_suffix(".pdf"))
    fig.savefig(OUT.with_suffix(".png"), dpi=300)
    print("wrote", OUT.with_suffix(".pdf"), OUT.with_suffix(".png"))


if __name__ == "__main__":
    main()

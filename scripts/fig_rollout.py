"""Build the rollout figure: boom standoffs on top, success rates of DP-Full and DP-Angles below.

Run with: uv run --with matplotlib python scripts/fig_rollout.py [--divider]
Success counts are Table II of the paper (20 trials per cell). The boom illustration is BOOM_IMAGE.
The --divider flag replaces the dashed training box with a solid line separating training from
unseen distances and writes a separate *_divider file.
"""

from __future__ import annotations

import argparse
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
BOOM_IMAGE = ROOT / "notes" / "figures" / "SUCCESS FIG.png"
# Horizontal centers of the "1.0 m", "1.5 m", "2.0 m" labels as fractions of the full image width, measured from pixels.
LABEL_FRACS_FULL = (0.480, 0.694, 0.906)
IMAGE_CROP_LEFT = 0.08  # fraction of the image width trimmed off the left edge
IMAGE_LABEL_TOP = 0.60  # top of the length labels as a fraction of the image height, measured from pixels
LABEL_FRACS = tuple((f - IMAGE_CROP_LEFT) / (1 - IMAGE_CROP_LEFT) for f in LABEL_FRACS_FULL)

TRIALS = 20
TRAIN_STANDOFF = 0  # index of the only standoff used for demonstrations
TASKS = list(TASK_COLORS)  # Ring Over Peg, Cable Stringing, Whiteboard Drawing
AVG_LABEL = "Cross-Task Average"
AVG_COLOR = "#4A4A4A"
TRAIN_LABEL = "Training Data"
DIVIDER_LABELS = ("Training Distance", "Unseen Distance")

# Successes out of TRIALS per standoff, in TASKS order. None marks an unevaluated cell.
POLICIES = {
    "DP-Full": [[19, 20, 20], [0, 1, 2], None],
    "DP-Angles": [[19, 18, 19], [17, 11, 16], [14, 17, 13]],
}

FIG_W = 3.5  # IEEE single-column width in inches
PNG_WIDTH_PX = 1000
PDF_RASTER_DPI = 600  # embedded illustration is resampled at this dpi; vectors are unaffected
MARGIN_L, MARGIN_R = 0.92, 0.02
TICK_LABEL_W = 0.33  # room reserved for the "100 %" tick labels; policy names end just left of it
PLOT_W = FIG_W - MARGIN_L - MARGIN_R
BOOM_H = FIG_W * 708 / (2000 * (1 - IMAGE_CROP_LEFT))  # cropped illustration spans the full width at native aspect
GROUP_X = [f * FIG_W for f in LABEL_FRACS]  # bar group centers in inches, under the length labels
BOOM_GAP = 0.22  # room for the training-length label above the dashed box
BOOM_OVERLAP = 0.20  # the illustration's transparent lower band slides behind the plots to save height
ROW_H = 0.82
ROW_GAP = 0.12
LEGEND_H = 0.36
LEGEND_GAP = 0.03
MARGIN_T, MARGIN_B = 0.04, 0.04
BAR_W = 0.18
BAR_GAP = 0.025
GROUP_W = 3 * BAR_W + 2 * BAR_GAP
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
    ax = ax_at(fig, y0, BOOM_H, x0=0, w=FIG_W)
    ax.set_zorder(-1)  # behind the bar axes, which are transparent
    ax.set_xlim(0, FIG_W)
    ax.set_ylim(0, 1)
    ax.axis("off")
    if BOOM_IMAGE.exists():
        img = plt.imread(BOOM_IMAGE)
        img = img[:, int(IMAGE_CROP_LEFT * img.shape[1]):]
        ax.imshow(img, extent=(0, FIG_W, 0, 1), aspect="auto", interpolation="lanczos")
        return
    ax.add_patch(Rectangle((0.02, 0.05), FIG_W - 0.04, 0.9, facecolor="none", edgecolor=MUTED,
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
    fig.text((MARGIN_L - TICK_LABEL_W) / FIG_W, (y0 + ROW_H / 2) / fig.get_figheight(), name,
             fontsize=8.5, color=INK, va="center", ha="right", path_effects=bold(INK))
    ax = ax_at(fig, y0, ROW_H)
    ax.patch.set_alpha(0)
    ax.set_xlim(MARGIN_L, FIG_W - MARGIN_R)  # x in figure inches so groups sit under the image labels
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
    for center, cell in zip(GROUP_X, counts):
        if cell is None:
            ax.add_patch(Rectangle((center - GROUP_W / 2 - 0.04, 0), GROUP_W + 0.08, 115,
                                   facecolor=NO_DATA, edgecolor="none", zorder=1))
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
    w = GROUP_W + 0.1
    x0 = GROUP_X[TRAIN_STANDOFF] - w / 2
    ax.add_patch(Rectangle((x0, y_bottom), w, y_top - y_bottom, facecolor="none", edgecolor=TRAIN_EDGE,
                           linewidth=1.5, linestyle=(0, (3, 1.6)), zorder=5))
    ax.text(x0, y_top + 0.03, TRAIN_LABEL, ha="left", va="bottom", fontsize=6.5, color=TRAIN_EDGE,
            path_effects=bold(TRAIN_EDGE, 0.3), zorder=6)


def add_divider(fig, y_bottom, y_top, y_line_top):
    """Solid line between the training-distance group and the unseen ones, labeled on both sides."""
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, FIG_W)
    ax.set_ylim(0, fig.get_figheight())
    ax.axis("off")
    x = (GROUP_X[TRAIN_STANDOFF] + GROUP_X[TRAIN_STANDOFF + 1]) / 2
    ax.plot([x, x], [y_bottom, y_line_top], color=TRAIN_EDGE, linewidth=1.2, solid_capstyle="butt", zorder=5)
    unseen = [g for i, g in enumerate(GROUP_X) if i != TRAIN_STANDOFF]
    for label, cx in zip(DIVIDER_LABELS, (GROUP_X[TRAIN_STANDOFF], sum(unseen) / len(unseen))):
        ax.text(cx, y_top + 0.03, label, ha="center", va="bottom", fontsize=7, color=TRAIN_EDGE,
                path_effects=bold(TRAIN_EDGE))


def add_legend(fig, y0):
    """Task color legend centered under the bar rows."""
    ax = ax_at(fig, y0, LEGEND_H)
    ax.axis("off")
    handles = [Patch(facecolor=c, edgecolor="none", label=t) for t, c in TASK_COLORS.items()]
    handles.append(Line2D([], [], color=AVG_COLOR, linewidth=1.0, marker="D", markersize=4.5,
                          markeredgecolor="white", markeredgewidth=0.8, label=AVG_LABEL))
    handles = [handles[0], handles[2], handles[1], handles[3]]  # legend fills columns first; this reads row by row
    ax.legend(handles=handles, loc="center", ncol=2, frameon=False, fontsize=7,
              handlelength=0.9, handleheight=0.9, columnspacing=1.6, handletextpad=0.4, labelspacing=0.5)


def main():
    """Render the figure to PDF and PNG, with a dashed training box or a solid divider line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--divider", action="store_true", help="solid training/unseen divider instead of the box")
    divider = parser.parse_args().divider
    out = OUT.with_name(OUT.name + "_divider") if divider else OUT
    fig_h = MARGIN_B + LEGEND_H + LEGEND_GAP + 2 * ROW_H + ROW_GAP + BOOM_GAP + BOOM_H - BOOM_OVERLAP + MARGIN_T
    fig = plt.figure(figsize=(FIG_W, fig_h))
    y = fig_h - MARGIN_T - BOOM_H
    add_boom(fig, y)
    label_top = y + (1 - IMAGE_LABEL_TOP) * BOOM_H  # just above the "1.0 m" text in the illustration
    y += BOOM_OVERLAP - BOOM_GAP
    box_top = y + 0.04  # box stands just proud of the first row's headroom
    for k, (name, counts) in enumerate(POLICIES.items()):
        y -= ROW_H + (ROW_GAP if k else 0)
        add_bars(fig, y, name, counts)
    if divider:
        add_divider(fig, y, box_top, label_top)
    else:
        add_training_box(fig, y, box_top)
    add_legend(fig, MARGIN_B)
    fig.savefig(out.with_suffix(".pdf"), dpi=PDF_RASTER_DPI)
    fig.savefig(out.with_suffix(".png"), dpi=PNG_WIDTH_PX / FIG_W)
    print("wrote", out.with_suffix(".pdf"), out.with_suffix(".png"))


if __name__ == "__main__":
    main()

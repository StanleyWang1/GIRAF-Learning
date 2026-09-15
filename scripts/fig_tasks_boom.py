"""Build the task overview figure: four wrist-camera frames per task next to boom extension d3 over time.

Run with: uv run --with matplotlib python scripts/fig_tasks_boom.py [--shared]
The --shared flag puts all tasks on one d3 and time axis and writes a separate *_shared file.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, transforms
from matplotlib.patheffects import withStroke
from matplotlib.ticker import FormatStrFormatter, MaxNLocator, MultipleLocator

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notes" / "figures" / "fig5_tasks_boom"

# (title, episode folder, task color, frame timestamps in seconds since episode start)
TASKS = [
    ("Ring over peg", "ring_over_peg_episode_0001", "#C0392B", (0.0, 8.0, 14.0, 24.0)),
    ("Cable stringing", "cable_stringing_episode_0002", "#2B6CB0", (5.0, 15.0, 27.0, 36.0)),
    ("Whiteboard drawing", "whiteboard_checkmark_episode_0008", "#2E8B57", (0.0, 7.0, 11.0, 14.0)),
]

D3_INDEX = 2
FIG_W = 7.16  # IEEE two-column text width in inches
FRAME_H = 0.78
FRAME_W = FRAME_H * 4 / 3
FRAME_GAP = 0.04
ROW_GAP = 0.19  # shared strip: next row title on the left, tick labels on the right
ROW_GAP_BARE = 0.16  # row gap when tick labels are hidden
XTICK_H = 0.13  # tick labels under the last row
XLABEL_H = 0.11  # extra room for the single "Time (s)" label under the last row
MARGIN_T = 0.04
MARGIN_B = 0.03
MARGIN_L = 0.02
PLOT_X0 = MARGIN_L + 4 * FRAME_W + 3 * FRAME_GAP + 0.44
PLOT_X1 = FIG_W - 0.05
INK = "#222222"
MUTED = "#6B6B6B"
GRID = "#DDDDDD"
ARIAL = Path.home() / ".local" / "share" / "fonts" / "arial.ttf"

if ARIAL.exists():
    font_manager.fontManager.addfont(str(ARIAL))

plt.rcParams.update({
    "font.family": "Arial",
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial",
    "mathtext.bf": "Arial",
    "font.size": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.edgecolor": MUTED,
    "axes.linewidth": 0.6,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.labelcolor": INK,
    "pdf.fonttype": 42,
})


def load_episode(folder: Path):
    """Return control times, d3 trace, policy-frame times and video frame offset."""
    rows = [json.loads(line) for line in (folder / "data.jsonl").open()]
    t0 = rows[0]["monotonic_ns"]
    control = [r for r in rows if r["event"] == "control"]
    t = np.array([(r["monotonic_ns"] - t0) / 1e9 for r in control])
    d3 = np.array([r["joint_position"][D3_INDEX] for r in control])
    frame_t = np.array([(r["monotonic_ns"] - t0) / 1e9 for r in rows if r["event"] == "policy"])
    cap = cv2.VideoCapture(str(folder / "camera.mp4"))
    offset = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) - len(frame_t)
    return t, d3, frame_t, offset, cap


def grab_frame(cap, frame_t, offset, when):
    """Read the video frame whose policy timestamp is closest to `when`."""
    idx = int(np.argmin(np.abs(frame_t - when))) + offset
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError(f"could not read frame {idx}")
    return frame[:, :, ::-1], frame_t[idx - offset]


def bold(color, width=0.5):
    """Path effect that emboldens Arial Regular, the only Arial face installed."""
    return [withStroke(linewidth=width, foreground=color)]


BADGE_SIZE = 8.5
BADGE_SIDE = BADGE_SIZE * 1.55  # square side in points


def badge(ax, x, y, number, color, size=BADGE_SIZE, coords="axes", shift_pt=(0.0, 0.0)):
    """Draw a numbered square badge in the task color, optionally shifted by (dx, dy) points."""
    tr = ax.transAxes if coords == "axes" else ax.transData
    tr = transforms.offset_copy(tr, fig=ax.figure, x=shift_pt[0], y=shift_pt[1], units="points")
    if shift_pt[1]:
        anchor = ax.transAxes if coords == "axes" else ax.transData
        tip = transforms.offset_copy(anchor, fig=ax.figure, x=shift_pt[0], y=shift_pt[1], units="points")
        ax.annotate("", xy=(x, y), xycoords=anchor, xytext=(x, y), textcoords=tip,
                    arrowprops=dict(arrowstyle="-", color=color, linewidth=0.8, shrinkA=0, shrinkB=0), zorder=8)
    ax.plot([x], [y], marker="s", markersize=BADGE_SIDE, markerfacecolor=color, markeredgecolor="white",
            markeredgewidth=0.8, linestyle="none", transform=tr, zorder=9, clip_on=False)
    ax.text(x, y, str(number), transform=tr, ha="center", va="center_baseline", fontsize=size,
            color="white", zorder=10, path_effects=bold("white", 0.4))


def add_frames(fig, y0, task, episode):
    """Place the four framed screenshots for one task row; return frame times."""
    title, folder, color, times = task
    t, d3, frame_t, offset, cap = episode
    fig.text(MARGIN_L / FIG_W, (y0 + FRAME_H + 0.035) / fig.get_figheight(), title,
             fontsize=9.5, color=color, va="bottom", ha="left", path_effects=bold(color))
    actual = []
    for k, when in enumerate(times):
        img, t_k = grab_frame(cap, frame_t, offset, when)
        actual.append(t_k)
        x = MARGIN_L + k * (FRAME_W + FRAME_GAP)
        ax = fig.add_axes([x / FIG_W, y0 / fig.get_figheight(), FRAME_W / FIG_W, FRAME_H / fig.get_figheight()])
        ax.imshow(img, interpolation="lanczos")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(color); sp.set_linewidth(1.6)
        badge(ax, 0.115, 0.845, k + 1, color)
    return t, d3, np.array(actual), color


def stagger(ax, marks, values):
    """Point offsets (dx, dy) that move a badge just far enough to clear earlier badges."""
    px = ax.transData.transform(np.column_stack([marks, values])) * 72 / ax.figure.dpi
    mid = ax.transAxes.transform([[0, 0], [0, 1]])[:, 1].mean() * 72 / ax.figure.dpi
    clearance = BADGE_SIDE + 2
    placed, offsets = [], []
    for k in range(len(marks)):
        direction = -1 if px[k, 1] > mid else 1  # push into the fill, not off the axes
        dy = 0.0
        while any(np.all(np.abs(px[k] + (0, dy) - q) < clearance) for q in placed):
            dy += direction * 1.0
        placed.append(px[k] + (0, dy))
        offsets.append((0.0, dy))
    return offsets


def add_plot(fig, y0, t, d3, marks, color, label_x, ylim, xmax, hide_xticks):
    """Draw d3 over time with numbered markers at the screenshot times."""
    ax = fig.add_axes([PLOT_X0 / FIG_W, y0 / fig.get_figheight(), (PLOT_X1 - PLOT_X0) / FIG_W, FRAME_H / fig.get_figheight()])
    lo, hi = ylim
    pad = 0.12 * (hi - lo)
    ax.fill_between(t, lo - pad, d3, color=color, alpha=0.10, linewidth=0)
    ax.plot(t, d3, color=color, linewidth=1.4, solid_capstyle="round")
    ax.set_xlim(0, xmax)
    ax.set_ylim(lo - pad, hi + pad)
    ax.xaxis.set_major_locator(MultipleLocator(10 if xmax > 30 else 5))
    ax.yaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 5]))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.grid(axis="y", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=2.5, width=0.6, pad=2)
    ax.set_ylabel(r"$d_3$ (m)", labelpad=3, path_effects=bold(INK))
    if label_x:
        ax.set_xlabel("Time (s)", labelpad=1.5, path_effects=bold(INK))
    if hide_xticks:
        ax.tick_params(axis="x", labelbottom=False)
    ax.figure.canvas.draw()
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_color(INK)
        label.set_path_effects(bold(INK, 0.4))
    values = np.interp(marks, t, d3)
    for k, (tm, val, (_, dy)) in enumerate(zip(marks, values, stagger(ax, marks, values))):
        dx = 5.0 if tm < 0.03 * xmax else 0.0
        badge(ax, tm, val, k + 1, color, coords="data", shift_pt=(dx, dy))


def main():
    """Render the figure to PDF and PNG, per-task or shared d3 axis."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared", action="store_true", help="one d3 axis range for all tasks")
    shared = parser.parse_args().shared
    out = OUT.with_name(OUT.name + "_shared") if shared else OUT

    episodes = [load_episode(ROOT / "data" / task[1]) for task in TASKS]
    all_d3 = np.concatenate([ep[1] for ep in episodes])
    t_max = max(ep[0][-1] for ep in episodes)
    gap = ROW_GAP_BARE if shared else ROW_GAP
    row_h = FRAME_H + gap
    fig_h = len(TASKS) * row_h + XTICK_H + XLABEL_H + MARGIN_T + MARGIN_B
    fig = plt.figure(figsize=(FIG_W, fig_h))
    for i, (task, episode) in enumerate(zip(TASKS, episodes)):
        last = i == len(TASKS) - 1
        y0 = MARGIN_B + XLABEL_H + XTICK_H + (len(TASKS) - 1 - i) * row_h
        t, d3, marks, color = add_frames(fig, y0, task, episode)
        ylim = (all_d3.min(), all_d3.max()) if shared else (d3.min(), d3.max())
        add_plot(fig, y0, t, d3, marks, color, label_x=last, ylim=ylim,
                 xmax=t_max if shared else t[-1], hide_xticks=shared and not last)
        print(f"{task[0]}: frames at t = {np.round(marks, 2).tolist()} s, d3 range {d3.min():.3f}-{d3.max():.3f} m")
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=300)
    print("wrote", out.with_suffix(".pdf"), out.with_suffix(".png"))


if __name__ == "__main__":
    main()

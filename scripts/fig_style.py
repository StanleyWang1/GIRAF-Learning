"""Shared styling for paper figures: Arial everywhere, task colors, faux-bold helper."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patheffects import withStroke

TASK_COLORS = {
    "Ring Over Peg": "#C0392B",
    "Cable Stringing": "#2B6CB0",
    "Whiteboard Drawing": "#6ABF69",  # lightened so red and green separate for deutan/protan readers
}
INK = "#222222"
MUTED = "#6B6B6B"
GRID = "#DDDDDD"
ARIAL = Path.home() / ".local" / "share" / "fonts" / "arial.ttf"


def apply():
    """Register Arial and set the shared rcParams."""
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


def bold(color, width=0.5):
    """Path effect that emboldens Arial Regular, the only Arial face installed."""
    return [withStroke(linewidth=width, foreground=color)]

"""Shared figure style for the manuscript: 180 mm double-column width, Helvetica 5-7 pt, vector output."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                       # repository root
FIG = os.path.join(HERE, "output")
SRC = os.path.join(HERE, "source_data")
os.makedirs(SRC, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

MM = 1 / 25.4
W2 = 180 * MM                                      # double-column width

# palette (colour-blind safe)
C = dict(ours="#1F5FA8", ours_light="#A9C6E8", abi="#3A9AB2", dsmc="#6C8EBF",
         proto="#8C8C8C", oracle="#E69F00", out="#D55E00", inp="#9A9A9A",
         ml="#7A7A7A", ep="#B5838D", pe="#9C89B8", ef="#6B9080",
         grid="#E9E9E9", text="#222222", mute="#6F6F6F")

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 6.5, "axes.titlesize": 7, "axes.labelsize": 6.5, "xtick.labelsize": 6, "ytick.labelsize": 6.5,
    "legend.fontsize": 6, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2.2, "ytick.major.size": 2.2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#333333", "text.color": C["text"], "axes.labelcolor": C["text"],
    "xtick.color": "#333333", "ytick.color": "#333333", "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.dpi": 450, "figure.dpi": 150, "lines.linewidth": 1.0, "mathtext.default": "regular",
})


def panel(ax, letter, dx=-0.02, dy=1.04, **kw):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="right", **kw)


def clean(ax, grid="x"):
    ax.grid(axis=grid, color=C["grid"], lw=0.5, zorder=0)
    ax.set_axisbelow(True)


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("saved", name)

"""Helpers shared by the figure scripts: the house style, the label for an estimate with its interval, and saving.

The text of every figure is set in Computer Modern (the CMU Serif files in scripts/fonts/, SIL Open Font License), so
that a figure looks the same on every system and sits well next to typeset text. The estimate of a label is set in
ink. The interval after it is smaller and lighter, so that the eye reads the estimate first.
"""

import json
import logging
import os

import matplotlib as mpl
from matplotlib import font_manager
from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA, FIG = os.path.join(ROOT, "data"), os.path.join(ROOT, "figures")

SURF = "#ffffff"
INK, INK2, INTERVAL_INK = "#111111", "#4a4a4a", "#6f6f6f"
GRID, AXIS = "#e3e3e3", "#333333"
# one hue per system in every figure; one hue per judge; one per outcome of a registered prediction
BASELINE, PROTOCOL, FINAL = "#a6a6a6", "#8db3dd", "#1f4e8c"
SONNET, OFFICIAL = "#c8703a", "#1f4e8c"
HELD, NOT_HELD, NOT_READ = "#1f4e8c", "#c8553d", "#cfcfcf"
_ALIGN = {"left": 0.0, "center": 0.5, "right": 1.0, "bottom": 0.0, "top": 1.0}
# savefig options by file type: a PDF without its creation date is the same file on every rebuild
SAVE = {"png": {}, "pdf": {"metadata": {"CreationDate": None}}}


_FONTS = (
    ("CMUSerif-Roman.ttf", "normal", 400),
    ("CMUSerif-Italic.ttf", "italic", 400),
    ("CMUSerif-Bold.ttf", "normal", 700),
    ("CMUSerif-BoldItalic.ttf", "italic", 700),
)


def use_style():
    """Register the fonts of scripts/fonts/ and set the style every figure shares.

    The four files are entered with explicit weights and a normal width. Left to itself the font matcher reads the
    bold face as an expanded one and then prefers the roman face for bold text.
    """
    for name, style, weight in _FONTS:
        font_manager.fontManager.ttflist.append(
            font_manager.FontEntry(
                fname=os.path.join(HERE, "fonts", name),
                name="CMU Serif",
                style=style,
                variant="normal",
                weight=weight,
                stretch="normal",
                size="scalable",
            )
        )
    logging.getLogger("fontTools").setLevel(logging.ERROR)  # notes on the fonts' TeX table and timestamps
    mpl.rcParams.update(
        {
            "font.family": "CMU Serif",
            "font.size": 10,
            "mathtext.fontset": "cm",
            "axes.unicode_minus": True,
            "text.color": INK,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": INK,
            "axes.linewidth": 0.6,
            "axes.labelsize": 10,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "grid.color": GRID,
            "grid.linewidth": 0.5,
            "figure.facecolor": SURF,
            "axes.facecolor": SURF,
            "savefig.facecolor": SURF,
            "pdf.fonttype": 42,
        }
    )


def signed(x, digits=2):
    """A number with its sign, a true minus, and no negative zero."""
    return f"{0.0 if abs(x) < 0.5 * 10**-digits else x:+.{digits}f}".replace("-", "\u2212")


def bare_axes(ax, left=True):
    """Keep the bottom axis line (and the left one if asked); drop the others."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_visible(left)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), dpi=300, **SAVE[ext])


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def estimate_with_interval(
    target,
    xy,
    estimate,
    interval,
    size,
    bold=True,
    ha="left",
    va="center",
    prefix=None,
    surface=None,
    xycoords="data",
    zorder=6,
):
    """Draw `prefix estimate interval` on one baseline at xy. `target` is an Axes or a Figure.

    surface: a fill colour behind the text, to cover grid lines; None for no fill.
    """
    parts = []
    if prefix:
        parts.append(TextArea(prefix, textprops=dict(fontsize=size, color=INK2)))
    parts.append(TextArea(estimate, textprops=dict(fontsize=size, fontweight="bold" if bold else "normal", color=INK)))
    parts.append(TextArea(interval, textprops=dict(fontsize=size * 0.82, color=INTERVAL_INK)))
    box = HPacker(children=parts, align="baseline", pad=0, sep=size * 0.42)
    label = AnnotationBbox(
        box,
        xy,
        xycoords=xycoords,
        box_alignment=(_ALIGN[ha], _ALIGN[va]),
        frameon=surface is not None,
        pad=0.12 if surface is not None else 0.0,
        bboxprops=dict(fc=surface, ec="none", boxstyle="square,pad=0") if surface is not None else None,
        zorder=zorder,
    )
    target.add_artist(label)
    return label

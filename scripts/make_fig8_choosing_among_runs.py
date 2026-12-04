"""Figure 8: what several runs of one task hold together, and what each way of choosing among them reaches.

Two panels, official judge (three protocol runs per task) and development judge (four runs per task). Each row is the
hidden target of a choice minus one run, with its 95% interval and a line at zero. Hollow rows use the cards: the
oracle, which takes each card at its best level over the runs, and, under the development judge, every finding of the
five groups that most runs share. The other rows choose without the cards; under the development judge they read the
judge's score without the prior-art item.

Input: data/fig8_choosing_among_runs.json (build_data.py; held-out aggregates only).
Output: figures/fig8_choosing_among_runs.png (300 dpi), .pdf

    python scripts/make_fig9_choosing_among_runs.py
"""

import os

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from fig_text import BASELINE, DATA, FINAL, INK, INK2, bare_axes, load_json, save, signed, use_style

use_style()
F8 = load_json(os.path.join(DATA, "fig8_choosing_among_runs.json"))
XLIM, TICKS = (-2.6, 3.0), [-2, -1, 0, 1, 2]

ROW, HEAD, AXIS_ROOM = 0.235, 0.62, 0.72  # inches per row, per panel heading, and for the axis below a panel
height = sum(HEAD + ROW * len(p["rows"]) + AXIS_ROOM for p in F8["panels"]) + 0.3
fig = plt.figure(figsize=(7.2, height))
LABEL_X, AX_LEFT, AX_WIDTH, VALUE_X = 0.03, 0.45, 0.36, 0.975

top = height - 0.12
for panel in F8["panels"]:
    n = len(panel["rows"])
    fig.text(LABEL_X, (top - 0.2) / height, panel["title"], fontsize=10.5, fontweight="bold", va="center")
    fig.text(
        LABEL_X,
        (top - 0.42) / height,
        f"{panel['pool']}; one run reaches {panel['one_run']:.2f} of 10",
        fontsize=8.3,
        color=INK2,
        va="center",
    )
    box_top = top - HEAD
    box_height = ROW * n
    ax = fig.add_axes([AX_LEFT, (box_top - box_height) / height, AX_WIDTH, box_height / height])
    ax.axvline(0, color=INK2, lw=0.7, zorder=1)
    for i, r in enumerate(panel["rows"]):
        y = n - 1 - i
        oracle = r["kind"] == "oracle"
        colour = BASELINE if r["kind"] in ("oracle", "chance") else FINAL
        ax.plot([r["lo"], r["hi"]], [y, y], color=colour, lw=1.8, solid_capstyle="butt", zorder=2)
        ax.plot(
            [r["mean"]],
            [y],
            "o",
            ms=5.5,
            zorder=3,
            mfc="white" if oracle else colour,
            mec=INK2 if oracle else colour,
            mew=1.1,
        )
        yf = (box_top - (i + 0.5) * ROW) / height
        fig.text(LABEL_X, yf, r["label"], fontsize=8.6, va="center", color=INK2 if oracle else INK)
        fig.text(
            VALUE_X,
            yf,
            f"{signed(r['mean'])}  [{signed(r['lo'])}, {signed(r['hi'])}]",
            fontsize=8,
            va="center",
            ha="right",
            color=INK if not oracle else INK2,
        )
    ax.set_ylim(-0.5, n - 0.5)
    ax.set_xlim(*XLIM)
    ax.set_yticks([])
    ax.set_xticks(TICKS)
    ax.set_xticklabels([signed(t, 0) if t else "0" for t in TICKS])
    ax.tick_params(axis="x", labelsize=8)
    ax.set_xlabel("hidden target, choice $-$ one run (0 to 10 scale)", fontsize=8.6)
    bare_axes(ax, left=False)
    top = box_top - box_height - AXIS_ROOM

fig.text(
    LABEL_X,
    0.1 / height,
    "Dot: mean; bar: 95% interval. Hollow: readings that use the cards. Grey filled: five findings at random.",
    fontsize=8.3,
    color=INK2,
    va="bottom",
)
save(fig, "fig8_choosing_among_runs")
print("ok fig8")

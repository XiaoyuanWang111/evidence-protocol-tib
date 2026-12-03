"""Figure 10: a verifier across runs, where the truth is known and on the benchmark's own findings.

Four panels. Each row is the share of findings refuted, with its 95% interval: on findings of agent runs on planted
worlds, beside a hold-out of random rows, agreement between runs and testing on new batches; where the rule stops,
with the model step in place; on agent runs on worlds with an artifact between batches; on the findings of the
benchmark's held-out tasks. Colour:
the finding's cause (an artifact inside batches, an artifact between batches, a true effect), grey for all findings
whatever their cause. Hollow rows: the same check on a grouping that carries nothing. Where two rows share a label,
the label stands once beside the pair and a tag before the axis names the class of findings of each row. No text is
set below 10 points, so that the figure reads at the width of a page's column.

Input: data/fig10_verifier_across_runs.json (build_data.py; held-out aggregates only).
Output: figures/fig10_verifier_across_runs.png (300 dpi), .pdf

    python scripts/make_fig10_verifier_across_runs.py
"""

import os

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from fig_text import DATA, FINAL, GRID, INK, INK2, NOT_HELD, bare_axes, load_json, save, use_style
from matplotlib.lines import Line2D

use_style()
F10 = load_json(os.path.join(DATA, "fig10_verifier_across_runs.json"))
TICKS = [0, 0.25, 0.5, 0.75, 1]
# the finding's cause: colour and marker
CLASS = {
    "artifact": (NOT_HELD, "o", "artifact inside batches"),
    "between": (NOT_HELD, "D", "artifact between batches"),
    "true": (FINAL, "o", "true effect"),
    "all": (INK2, "o", "all findings, whatever their cause"),
}
TAG = {"artifact": "artifact", "true": "true"}  # the class of each of two rows under one label
TITLE, TEXT = 12, 10  # points: panel titles, and every other text

WIDTH = 7.2
ROW, HEAD, AXIS_ROOM, LEGEND = 0.235, 0.66, 0.74, 0.84  # inches per row, panel heading, axis below a panel, legend
LABEL_X, AX_LEFT, AX_RIGHT, VALUE_X = 0.15, 3.45, 5.7, 7.08  # inches
TAG_ROOM = 0.6  # inches before the axis that a tag takes, in a panel with pairs of rows
height = sum(HEAD + ROW * len(p["rows"]) + AXIS_ROOM for p in F10["panels"]) + LEGEND + 0.36
fig = plt.figure(figsize=(WIDTH, height))
renderer = fig.canvas.get_renderer()


def fx(inches):
    return inches / WIDTH


def fy(inches):
    return inches / height


def label_lines(label, room):
    """The label on one line, or split after its comma when it is wider than the room it has."""
    probe = fig.text(0, 0, label, fontsize=TEXT)
    wide = probe.get_window_extent(renderer).width / fig.dpi > room
    probe.remove()
    return label.replace(", ", ",\n", 1) if wide and ", " in label else label


top = height - 0.12
for panel in F10["panels"]:
    n = len(panel["rows"])
    labels = [r["label"] for r in panel["rows"]]
    paired = any(labels.count(label) > 1 for label in labels)
    fig.text(fx(LABEL_X), fy(top - 0.2), panel["title"], fontsize=TITLE, fontweight="bold", va="center")
    fig.text(fx(LABEL_X), fy(top - 0.45), panel["subtitle"], fontsize=TEXT, color=INK2, va="center")
    box_top = top - HEAD
    box_height = ROW * n
    ax = fig.add_axes([fx(AX_LEFT), fy(box_top - box_height), fx(AX_RIGHT - AX_LEFT), fy(box_height)])
    for t in TICKS:
        ax.axvline(t, color=GRID, lw=0.6, zorder=0)
    for i, r in enumerate(panel["rows"]):
        y = n - 1 - i
        colour, marker, _ = CLASS[r["class"]]
        hollow = r["kind"] == "random"
        ax.plot([r["lo"], r["hi"]], [y, y], color=colour, lw=1.8, solid_capstyle="butt", zorder=2)
        ax.plot(
            [r["mean"]],
            [y],
            marker,
            ms=5.0 if marker == "D" else 5.5,
            zorder=3,
            mfc="white" if hollow else colour,
            mec=colour,
            mew=1.1,
            clip_on=False,
        )
        yf = fy(box_top - (i + 0.5) * ROW)
        count = labels.count(r["label"])
        if labels.index(r["label"]) == i:  # a label stands once, in the middle of the rows that share it
            room = AX_LEFT - LABEL_X - (TAG_ROOM if paired else 0.1)
            fig.text(
                fx(LABEL_X),
                fy(box_top - (i + count / 2) * ROW),
                label_lines(r["label"], room),
                fontsize=TEXT,
                va="center",
                linespacing=1.05,
                color=INK2 if hollow else INK,
            )
        if count > 1:
            fig.text(fx(AX_LEFT - 0.08), yf, TAG[r["class"]], fontsize=TEXT, va="center", ha="right", color=colour)
        fig.text(
            fx(VALUE_X),
            yf,
            # three decimals, rounded as the pages round them
            "{:.3f}  [{:.3f}, {:.3f}]".format(r["mean"], r["lo"], r["hi"]).replace("-", "−"),
            fontsize=TEXT,
            va="center",
            ha="right",
            color=colour,
        )
    ax.set_ylim(-0.5, n - 0.5)
    ax.set_xlim(-0.02, 1.02)
    ax.set_yticks([])
    ax.set_xticks(TICKS)
    ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
    ax.tick_params(axis="x", labelsize=TEXT)
    ax.set_xlabel("share of findings refuted", fontsize=TEXT)
    bare_axes(ax, left=False)
    top = box_top - box_height - AXIS_ROOM

handles = [
    Line2D([], [], color=c, marker=m, ms=5.5 if m == "o" else 5.0, lw=1.8, label=label) for c, m, label in CLASS.values()
]
handles.append(
    Line2D([], [], color=INK2, marker="o", ms=5.5, mfc="white", lw=1.8, label="on a grouping that carries nothing")
)
fig.legend(
    handles=handles,
    loc="lower left",
    bbox_to_anchor=(fx(LABEL_X - 0.07), fy(0.36)),
    ncol=2,
    frameon=False,
    fontsize=TEXT,
    handlelength=2.2,
    columnspacing=1.6,
)
fig.text(
    fx(LABEL_X),
    fy(0.1),
    "Share of findings refuted, with its 95% interval; for true findings, one minus the share kept.",
    fontsize=TEXT,
    color=INK2,
    va="bottom",
)
save(fig, "fig10_verifier_across_runs")
print("ok fig10")

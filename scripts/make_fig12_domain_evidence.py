"""Figure 12: domain evidence choosing which grouping columns the rule tests, on planted worlds with seven grouping
columns.

One panel per class of findings and rule. Rows: the evidence a domain step reads before it labels each grouping
column. Columns: the selections made from its labels (the processing columns, the noted ones, the processing columns
weighted to the noted ones). In each cell the filled mark is the selection and the hollow mark below it random columns
of the same number, with the selection's estimate right of the cell's axis; the dashed line is the rule over every
column and the dotted line the rule over the batch column alone, neither of which depends on the evidence. Each mark is
a share (0 to 1) with its 95% interval, named under each axis: refuted, or kept for true effects. Claims are built from
the answer key. No text is set below 10 points, so that the figure reads at the width of a page's column.

Input: data/fig12_domain_evidence.json (build_data.py; aggregates only).
Output: figures/fig12_domain_evidence.png (300 dpi), .pdf

    python scripts/make_fig12_domain_evidence.py
"""

import os
import sys

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from fig_text import DATA, FINAL, GRID, INK, INK2, NOT_HELD, bare_axes, load_json, save, use_style
from matplotlib.lines import Line2D

PATH = os.path.join(DATA, "fig12_domain_evidence.json")
if not os.path.isfile(PATH):  # build_data.py writes it once its readout file is in sources/
    print("no data/fig12_domain_evidence.json: figure 12 not drawn")
    sys.exit(0)
use_style()
F12 = load_json(PATH)
# the finding's cause: colour and marker, as in figures 10 and 11
CLASS = {
    "artifact": (NOT_HELD, "o", "artifact inside batches"),
    "between": (NOT_HELD, "D", "artifact between batches"),
    "true": (FINAL, "o", "true effect"),
}
MEASURE = {"refuted": "share refuted", "kept": "share kept"}
TITLE, TEXT = 12, 10  # points: panel titles, and every other text

WIDTH = 7.2
ROW, HEAD, AXIS_ROOM, LEGEND = 0.34, 0.94, 0.6, 0.86  # inches per row, panel heading, axis below a panel, legend
LABEL_X, CELLS_LEFT, CELLS_RIGHT = 0.15, 2.0, 7.08  # inches
VALUE_ROOM, PAD, LINE = 0.43, 0.16, 0.165  # inches right of a cell's axis for its value; before the axis; header line
VALUE_GAP = 0.05  # inches from the end of a cell's axis to its value, so that the value sits by its own axis
OFFSET = 0.17  # the selection above the middle of its row, random columns below it, in rows
fig = plt.figure(figsize=(WIDTH, 1))
renderer = fig.canvas.get_renderer()


def text_width(text):
    probe = fig.text(0, 0, text, fontsize=TEXT)
    width = probe.get_window_extent(renderer).width / fig.dpi
    probe.remove()
    return width


def wrap(text, room):
    """Words in lines no wider than the room, in inches."""
    lines = []
    for word in text.split():
        if lines and text_width(f"{lines[-1]} {word}") <= room:
            lines[-1] += f" {word}"
        else:
            lines.append(word)
    return lines


WIDTH_OF_CELL = (CELLS_RIGHT - CELLS_LEFT) / max(len(p["columns"]) for p in F12["panels"])


def header_lines(column):
    return wrap(column["label"], WIDTH_OF_CELL - PAD - 0.04)


HEADER = max(LINE * len(header_lines(c)) for p in F12["panels"] for c in p["columns"]) + 0.14
heights = [HEAD + HEADER + ROW * len(p["rows"]) + AXIS_ROOM for p in F12["panels"]]
height = sum(heights) + LEGEND + 0.56
fig.set_size_inches(WIDTH, height)


def fx(inches):
    return inches / WIDTH


def fy(inches):
    return inches / height


top = height - 0.1
for panel in F12["panels"]:
    n = len(panel["rows"])
    colour, marker, _ = CLASS[panel["class"]]
    ref = panel["reference"]
    fig.text(fx(LABEL_X), fy(top - 0.2), panel["title"], fontsize=TITLE, fontweight="bold", va="center")
    fig.text(
        fx(LABEL_X),
        fy(top - 0.37),
        "{}.\nDashed: every column, {:.3f}; dotted: the batch column alone, {:.3f}".format(
            panel["subtitle"], ref["every_column"]["mean"], ref["batch_alone"]["mean"]
        ),
        fontsize=TEXT,
        color=INK2,
        va="top",
        linespacing=1.3,
    )
    head_top = top - HEAD
    box_top = head_top - HEADER
    box_height = ROW * n
    fig.text(
        fx(LABEL_X), fy(head_top - 0.02), "evidence the step reads", fontsize=TEXT, va="top", color=INK2, style="italic"
    )
    for i, r in enumerate(panel["rows"]):
        fig.text(fx(LABEL_X), fy(box_top - (i + 0.5) * ROW), r["label"], fontsize=TEXT, va="center", color=INK)
    width = (CELLS_RIGHT - CELLS_LEFT) / len(panel["columns"])
    for j, column in enumerate(panel["columns"]):
        left = CELLS_LEFT + j * width
        for k, line in enumerate(header_lines(column)):
            fig.text(fx(left + PAD), fy(head_top - LINE * k), line, fontsize=TEXT, va="top", color=INK)
        ax_w = width - VALUE_ROOM - PAD - 0.06
        ax = fig.add_axes([fx(left + PAD), fy(box_top - box_height), fx(ax_w), fy(box_height)])
        for t in (0, 0.5, 1):
            ax.axvline(t, color=GRID, lw=0.6, zorder=0)
        ax.axvline(ref["every_column"]["mean"], color=INK2, lw=0.8, ls=(0, (3, 2)), zorder=1)
        ax.axvline(ref["batch_alone"]["mean"], color=INK, lw=0.9, ls=(0, (1, 1.5)), zorder=1)
        for i, r in enumerate(panel["rows"]):
            cell = r["cells"][j]
            y = n - 1 - i
            for part, dy, hollow in (("selection", OFFSET, False), ("random", -OFFSET, True)):
                c = cell[part]
                ax.plot(
                    [c["lo"], c["hi"]],
                    [y + dy, y + dy],
                    color=colour,
                    lw=1.0 if hollow else 1.8,
                    alpha=0.75 if hollow else 1.0,
                    solid_capstyle="butt",
                    zorder=2,
                )
                ax.plot(
                    [c["mean"]],
                    [y + dy],
                    marker,
                    ms=(4.0 if marker == "D" else 4.4) if hollow else (4.6 if marker == "D" else 5.0),
                    zorder=3,
                    mfc="white" if hollow else colour,
                    mec=colour,
                    mew=1.0,
                    clip_on=False,
                )
            yf = fy(box_top - (i + 0.5) * ROW + OFFSET * ROW)  # the selection's estimate, on its own line
            text = f"{cell['selection']['mean']:.3f}"  # three decimals, as the tables of docs/results.md
            fig.text(fx(left + PAD + ax_w + VALUE_GAP), yf, text, fontsize=TEXT, va="center", ha="left", color=colour)
        ax.set_ylim(-0.5, n - 0.5)
        ax.set_xlim(-0.03, 1.03)
        ax.set_yticks([])
        ax.set_xticks([0, 0.5, 1])
        ax.set_xticklabels(["0", "0.5", "1"])
        ax.tick_params(axis="x", labelsize=TEXT, length=2.5, pad=2)
        ax.set_xlabel(MEASURE[panel["measure"]], fontsize=TEXT, color=INK2, labelpad=2)
        bare_axes(ax, left=False)
    top = box_top - box_height - AXIS_ROOM

handles = [
    Line2D([], [], color=c, marker=m, ms=5.0 if m == "o" else 4.6, lw=1.8, label=label) for c, m, label in CLASS.values()
]
handles += [
    Line2D([], [], color=INK2, marker="o", ms=4.4, mfc="white", lw=1.0, label="random columns, as many"),
    Line2D([], [], color=INK2, lw=0.8, ls=(0, (3, 2)), label="every column"),
    Line2D([], [], color=INK, lw=0.9, ls=(0, (1, 1.5)), label="the batch column alone"),
]
fig.legend(
    handles=handles,
    loc="lower left",
    bbox_to_anchor=(fx(LABEL_X - 0.07), fy(0.56)),
    ncol=3,
    frameon=False,
    fontsize=TEXT,
    handlelength=2.2,
    columnspacing=1.2,
)
fig.text(
    fx(LABEL_X),
    fy(0.1),
    "Each mark: a share of findings with its 95% interval.\nHollow: random columns as many as the selection beside it.",
    fontsize=TEXT,
    color=INK2,
    va="bottom",
    linespacing=1.3,
)
save(fig, "fig12_domain_evidence")
print("ok fig12")

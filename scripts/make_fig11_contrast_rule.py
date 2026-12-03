"""Figure 11: the contrast rule beside the rule, the rule with the within-level test and the combined rule.

One panel per test. Rows: the four rules, each on the data's grouping and, hollow, on a grouping that carries
nothing. Columns: classes of findings by their cause in a planted world (an artifact made between batches, an artifact
inside batches, true effects) and all findings; on the benchmark, the findings each rule decides, all findings, and the
difference between the data's groupings and their random twins, on which a registered prediction of the contrast rule
was not held. Each cell is a share (0 to 1) with its 95% interval: refuted, or kept for true effects. No text is set
below 10 points, so that the figure reads at the width of a page's column.

Input: data/fig11_contrast_rule.json (build_data.py; held-out aggregates only).
Output: figures/fig11_contrast_rule.png (300 dpi), .pdf

    python scripts/make_fig11_contrast_rule.py
"""

import os

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from fig_text import DATA, FINAL, GRID, INK, INK2, NOT_HELD, bare_axes, load_json, save, use_style
from matplotlib.lines import Line2D

use_style()
F11 = load_json(os.path.join(DATA, "fig11_contrast_rule.json"))
# the finding's cause: colour and marker, as in figure 10
CLASS = {
    "between": (NOT_HELD, "D", "artifact between batches"),
    "artifact": (NOT_HELD, "o", "artifact inside batches"),
    "true": (FINAL, "o", "true effect"),
    "all": (INK2, "o", "all findings, whatever their cause"),
}
MEASURE = {"refuted": "share refuted", "kept": "share kept", "difference": "difference"}
TITLE, TEXT = 12, 10  # points: panel titles, and every other text

WIDTH = 7.2
ROW, HEAD, AXIS_ROOM, LEGEND = 0.235, 0.66, 0.46, 0.84  # inches per row, panel heading, axis below a panel, legend
LABEL_X, CELLS_LEFT, CELLS_RIGHT = 0.15, 2.3, 7.08  # inches
VALUE_ROOM, DIFF_VALUE_ROOM, PAD = 0.43, 1.4, 0.12  # inches right of a cell's axis for its value; before the axis
LINE = 0.165  # inches per line of a column's header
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


def column_widths(panel):
    """Equal cells; on the benchmark the difference column takes the room of its interval and of the registered
    reading set beside it."""
    if any(c["measure"] == "difference" for c in panel["columns"]):
        weights = [2.4 if c["measure"] == "difference" else 0.9 for c in panel["columns"]]
    else:
        weights = [1.0] * len(panel["columns"])
    unit = (CELLS_RIGHT - CELLS_LEFT) / sum(weights)
    return [w * unit for w in weights]


def header_lines(column, width):
    n = f" ({column['findings']})" if column["findings"] else ""
    return wrap(column["label"] + n, width - PAD - 0.04), MEASURE[column["measure"]]


def header_height(panel):
    widths = column_widths(panel)
    most = max(len(header_lines(c, w)[0]) for c, w in zip(panel["columns"], widths, strict=True))
    return LINE * (most + 1) + 0.08


heights = [HEAD + header_height(p) + ROW * len(p["rows"]) + AXIS_ROOM for p in F11["panels"]]
height = sum(heights) + LEGEND + 0.56
fig.set_size_inches(WIDTH, height)


def fx(inches):
    return inches / WIDTH


def fy(inches):
    return inches / height


top = height - 0.1
for panel in F11["panels"]:
    n = len(panel["rows"])
    fig.text(fx(LABEL_X), fy(top - 0.2), panel["title"], fontsize=TITLE, fontweight="bold", va="center")
    fig.text(fx(LABEL_X), fy(top - 0.45), panel["subtitle"], fontsize=TEXT, color=INK2, va="center")
    head_top = top - HEAD
    box_top = head_top - header_height(panel)
    box_height = ROW * n
    # row labels; a hollow row reads the same rule on a grouping that carries nothing
    for i, r in enumerate(panel["rows"]):
        hollow = r["kind"] != "data"
        fig.text(
            fx(LABEL_X),
            fy(box_top - (i + 0.5) * ROW),
            r["label"],
            fontsize=TEXT,
            va="center",
            color=INK2 if hollow else INK,
        )
    left = CELLS_LEFT
    for j, (column, width) in enumerate(zip(panel["columns"], column_widths(panel), strict=True)):
        colour, marker, _ = CLASS[column["class"]]
        difference = column["measure"] == "difference"
        room = DIFF_VALUE_ROOM if difference else VALUE_ROOM
        ax_w = width - room - PAD - 0.06
        lines, measure = header_lines(column, width)
        for k, line in enumerate(lines):
            fig.text(fx(left + PAD), fy(head_top - LINE * k), line, fontsize=TEXT, va="top", color=INK)
        fig.text(
            fx(left + PAD),
            fy(head_top - LINE * len(lines)),
            measure,
            fontsize=TEXT,
            va="top",
            color=INK2,
            style="italic",
        )
        ax = fig.add_axes([fx(left + PAD), fy(box_top - box_height), fx(ax_w), fy(box_height)])
        if difference:
            lo = min(c["lo"] for c in (r["cells"][j] for r in panel["rows"]) if c)
            hi = max(c["hi"] for c in (r["cells"][j] for r in panel["rows"]) if c)
            span = (min(-0.05, lo - 0.02), max(0.35, hi + 0.02))
            ticks = [0, 0.1, 0.2, 0.3]
            tick_labels = ["0", "0.1", "0.2", "0.3"]
        else:
            span, ticks, tick_labels = (-0.03, 1.03), [0, 0.5, 1], ["0", "0.5", "1"]
        for t in ticks:
            ax.axvline(t, color=GRID, lw=0.6, zorder=0)
        if difference:
            ax.axvline(0, color=INK2, lw=0.7, zorder=1)
        for i, r in enumerate(panel["rows"]):
            c = r["cells"][j]
            if c is None:
                continue
            y = n - 1 - i
            hollow = r["kind"] != "data"
            ax.plot([c["lo"], c["hi"]], [y, y], color=colour, lw=1.8, solid_capstyle="butt", zorder=2)
            ax.plot(
                [c["mean"]],
                [y],
                marker,
                ms=4.6 if marker == "D" else 5.0,
                zorder=3,
                mfc="white" if hollow else colour,
                mec=colour,
                mew=1.0,
                clip_on=False,
            )
            yf = fy(box_top - (i + 0.5) * ROW)
            if difference:  # the difference with its interval, as the registered prediction reads it
                text = "{:.3f}  [{:.3f}, {:.3f}]".format(c["mean"], c["lo"], c["hi"]).replace("-", "−")
            else:
                text = f"{c['mean']:.3f}"  # three decimals, rounded as the tables of docs/results.md round them
            fig.text(fx(left + width - 0.06), yf, text, fontsize=TEXT, va="center", ha="right", color=colour)
        registered = panel.get("registered")
        if registered and registered["column"] == j:
            i = registered["row"]  # the row below it has no difference: the registered reading stands there
            assert panel["rows"][i + 1]["cells"][j] is None
            fig.text(
                fx(left + width - 0.06),
                fy(box_top - (i + 1.5) * ROW),
                registered["text"],
                fontsize=TEXT,
                va="center",
                ha="right",
                color=NOT_HELD if registered["status"] == "not held" else INK2,
                bbox=dict(fc="white", ec="none", pad=1.0),  # the line at 0 passes behind it
            )
        ax.set_ylim(-0.5, n - 0.5)
        ax.set_xlim(*span)
        ax.set_yticks([])
        ax.set_xticks(ticks)
        ax.set_xticklabels(tick_labels)
        ax.tick_params(axis="x", labelsize=TEXT, length=2.5, pad=2)
        bare_axes(ax, left=False)
        left += width
    top = box_top - box_height - AXIS_ROOM

handles = [
    Line2D([], [], color=c, marker=m, ms=5.0 if m == "o" else 4.6, lw=1.8, label=label) for c, m, label in CLASS.values()
]
handles.append(
    Line2D([], [], color=INK2, marker="o", ms=5.0, mfc="white", lw=1.8, label="on a grouping that carries nothing")
)
fig.legend(
    handles=handles,
    loc="lower left",
    bbox_to_anchor=(fx(LABEL_X - 0.07), fy(0.56)),
    ncol=2,
    frameon=False,
    fontsize=TEXT,
    handlelength=2.2,
    columnspacing=1.6,
)
fig.text(
    fx(LABEL_X),
    fy(0.1),
    "Each cell: a share of findings with its 95% interval.\n"
    "The combined rule refutes a finding when the rule or the contrast rule does.",
    fontsize=TEXT,
    color=INK2,
    va="bottom",
    linespacing=1.3,
)
save(fig, "fig11_contrast_rule")
print("ok fig11")

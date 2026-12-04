"""Method figure (front page): what a protocol run does, step by step, and what the final system adds.

Two rows of three steps, then the records line that the final system adds when the run ends, then the kit that runs
alongside every step. No data: the steps are those of the protocol text and the referee in code/ (code/README.md
lists the phases).
Output: figures/fig7_method.png (300 dpi), .pdf

    python scripts/make_fig8_method.py
"""

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from fig_text import BASELINE, FINAL, INK, INK2, save, use_style
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

use_style()

STEPS = [
    ("Split", "before the task prompt, set aside\nindependent data units"),
    ("Lock", "form each finding on the other\nunits and lock its decision rule"),
    ("Run once", "apply each locked rule once\nto the units set aside"),
    ("Look again", "look for structure the findings\nmiss; check each finding against\nwhat the task requires"),
    ("Referee", "a separate process re-tests\neach finding with its own code"),
    ("Revise", "the agent revises its report\nwith the referee's verdicts"),
]

WIDTH, HEIGHT = 7.2, 4.25
fig = plt.figure(figsize=(WIDTH, HEIGHT))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, WIDTH)
ax.set_ylim(0, HEIGHT)
ax.axis("off")

left, box_w, gap = 0.15, 2.04, 0.38
box_h, head_h = 1.0, 0.34
row_top = (HEIGHT - 0.08, HEIGHT - 0.08 - box_h - 0.42)
span = 3 * box_w + 2 * gap


def arrow(start, end):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=11, color=INK2, lw=1.0))


for i, (name, text) in enumerate(STEPS):
    row, col = divmod(i, 3)
    x, top = left + col * (box_w + gap), row_top[row]
    ax.add_patch(
        FancyBboxPatch(
            (x, top - box_h), box_w, box_h, boxstyle="round,pad=0,rounding_size=0.07", fc="white", ec=FINAL, lw=1.2
        )
    )
    ax.add_patch(
        FancyBboxPatch(
            (x, top - head_h), box_w, head_h, boxstyle="round,pad=0,rounding_size=0.07", fc=FINAL, ec=FINAL, lw=1.2
        )
    )
    ax.text(
        x + box_w / 2,
        top - head_h / 2,
        f"{i + 1}  {name}",
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
        color="white",
    )
    ax.text(
        x + box_w / 2,
        top - head_h - (box_h - head_h) / 2,
        text,
        ha="center",
        va="center",
        fontsize=9.5,
        color=INK,
        linespacing=1.2,
    )
    if col < 2:
        mid = top - head_h - (box_h - head_h) / 2
        arrow((x + box_w + 0.03, mid), (x + box_w + gap - 0.03, mid))

# from step 3 to step 4: down from the end of the first row and back to the start of the second
x3 = left + 2 * (box_w + gap) + box_w / 2
x4 = left + box_w / 2
y_turn = row_top[0] - box_h - 0.21
ax.plot([x3, x3, x4], [row_top[0] - box_h - 0.02, y_turn, y_turn], color=INK2, lw=1.0, solid_joinstyle="miter")
arrow((x4, y_turn + 0.005), (x4, row_top[1] + 0.02))

# what the final system adds when the run ends
rec_top = row_top[1] - box_h - 0.3
rec_h = 0.56
x6 = left + 2 * (box_w + gap) + box_w / 2
arrow((x6, row_top[1] - box_h - 0.02), (x6, rec_top + 0.02))
ax.add_patch(
    FancyBboxPatch(
        (left, rec_top - rec_h),
        span,
        rec_h,
        boxstyle="round,pad=0,rounding_size=0.07",
        fc="#eaf1f9",
        ec=FINAL,
        lw=1.2,
        ls=(0, (4, 2)),
    )
)
ax.text(
    left + 0.16,
    rec_top - rec_h / 2,
    "Final system only: the records line",
    ha="left",
    va="center",
    fontsize=10,
    fontweight="bold",
    color=FINAL,
)
ax.text(
    left + 2.75,
    rec_top - rec_h / 2,
    "when the run ends, the kit writes under each finding\na line that cites by path the records of its validation",
    ha="left",
    va="center",
    fontsize=9.5,
    color=INK,
    linespacing=1.2,
)

# the kit, alongside every step
kit_top = rec_top - rec_h - 0.16
kit_h = 0.58
ax.add_patch(
    FancyBboxPatch(
        (left, kit_top - kit_h),
        span,
        kit_h,
        boxstyle="round,pad=0,rounding_size=0.07",
        fc="#f2f2f2",
        ec=BASELINE,
        lw=0.8,
    )
)
ax.text(
    left + span / 2,
    kit_top - kit_h / 2,
    "Throughout the run the kit records each executed step (time, file hashes, exit code) where the agent\n"
    "cannot rewrite it; after the run an audit checks the report against these records",
    ha="center",
    va="center",
    fontsize=9.5,
    color=INK,
    linespacing=1.2,
)
save(fig, "fig7_method")
print("ok fig7")

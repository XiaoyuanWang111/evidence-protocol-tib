"""Figure 3: the records line added to copies of finished runs, in four tests under two judges.

Left: the paired change in run score, copy - original. Right: the paired change in the hidden target.

Input: data/fig3_records_line_tests.csv (build_data.py; held-out aggregates only).
Output: figures/fig3_records_line_tests.png (300 dpi), .pdf

    python scripts/make_fig4_records_line_tests.py
"""

import csv
import os

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from fig_text import DATA, INK, INK2, OFFICIAL, SONNET, bare_axes, estimate_with_interval, save, signed, use_style

use_style()
with open(os.path.join(DATA, "fig3_records_line_tests.csv"), encoding="utf-8") as f:
    ROWS = list(csv.DictReader(f))


def label(row):
    tasks = "Development tasks" if row["tasks"] == "development" else "Held-out tasks"
    judge = "Sonnet" if "Sonnet" in row["judge"] else "official judge"
    size = f"{int(row['n']):d} runs" if row["unit"] == "runs" else f"{int(row['n']):d} tasks, later runs"
    return f"{tasks}, {judge}\n{size}"


registered = [row["ctl_n"] != "" for row in ROWS]  # the test without a no-line control had no registered threshold
ys = [3 * (len(ROWS) - 1 - i) for i in range(len(ROWS))]

fig = plt.figure(figsize=(7.2, 3.6))
ax = fig.add_axes([0.255, 0.175, 0.36, 0.70])
ax.axvline(0, color=INK, lw=0.6, zorder=1)
ax.axvline(1.5, color=INK, lw=0.8, ls=(0, (5, 3)), zorder=1)
for y, row in zip(ys, ROWS, strict=True):
    colour = SONNET if "Sonnet" in row["judge"] else OFFICIAL
    mean, se = float(row["run_mean"]), float(row["run_se"])
    ax.plot([mean - se, mean + se], [y, y], color=INK, lw=0.9, zorder=3)
    ax.plot([mean], [y], marker="o", ms=6, mfc=colour, mec="none", zorder=4)
    estimate_with_interval(ax, (mean + se + 0.35, y), signed(mean), f"(SE {se:.2f})", 9)
    if row["ctl_n"]:
        c_mean, c_se = float(row["ctl_mean"]), float(row["ctl_se"])
        ax.plot([c_mean - c_se, c_mean + c_se], [y - 1.0, y - 1.0], color="#8a8a8a", lw=0.9, zorder=3)
        ax.plot([c_mean], [y - 1.0], marker="o", ms=5, mfc="#ffffff", mec="#8a8a8a", mew=0.9, zorder=4)
        ax.text(
            max(c_mean + c_se, 1.5) + 0.35,
            y - 1.0,
            f"no line, {int(row['ctl_n']):d} runs: {signed(c_mean)} (SE {c_se:.2f})",
            ha="left",
            va="center",
            fontsize=7.8,
            color=INK2,
        )
ax.set_yticks(ys)
ax.set_yticklabels([label(row) for row in ROWS], fontsize=8.5, linespacing=1.1)
ax.set_ylim(-1.9, ys[0] + 1.1)
ax.set_xlim(-3.2, 9.6)
ax.set_xticks([-2, 0, 2, 4, 6, 8])
ax.set_xticklabels(["$-$2", "0", "2", "4", "6", "8"])
ax.set_xlabel("Change, copy $-$ original")
ax.xaxis.grid(True)
ax.set_axisbelow(True)
ax.tick_params(axis="y", length=0)
bare_axes(ax, left=False)
ax.set_title("Run score (0 to 100)", fontsize=10, fontweight="bold", loc="left", pad=16)
ax.text(0.0, 1.02, "dashed: registered threshold +1.5", transform=ax.transAxes, fontsize=8, color=INK2, va="bottom")

bx = fig.add_axes([0.70, 0.175, 0.265, 0.70])
bx.axvspan(-0.5, 0.5, color="#ededed", zorder=0)
bx.axvline(0, color=INK, lw=0.6, zorder=1)
for y, row in zip(ys, ROWS, strict=True):
    colour = SONNET if "Sonnet" in row["judge"] else OFFICIAL
    mean, se = float(row["hidden_mean"]), float(row["hidden_se"])
    bx.plot([mean - se, mean + se], [y, y], color=INK, lw=0.9, zorder=3)
    bx.plot([mean], [y], marker="o", ms=6, mfc=colour, mec="none", zorder=4)
    estimate_with_interval(bx, (mean + se + 0.06, y), signed(mean), f"(SE {se:.2f})", 9, surface="none")
bx.set_yticks([])
bx.set_ylim(-1.9, ys[0] + 1.1)
bx.set_xlim(-1.0, 2.05)
bx.set_xticks([-1, -0.5, 0, 0.5, 1])
bx.set_xticklabels(["$-$1", "$-$0.5", "0", "0.5", "1"])
bx.set_xlabel("Change, copy $-$ original")
bx.xaxis.grid(True)
bx.set_axisbelow(True)
bare_axes(bx, left=False)
bx.set_title("Hidden target (0 to 10)", fontsize=10, fontweight="bold", loc="left", pad=16)
bx.text(0.0, 1.02, r"shaded: registered band $\pm$0.5", transform=bx.transAxes, fontsize=8, color=INK2, va="bottom")

for j, (name, colour) in enumerate((("Claude Sonnet 5.5", SONNET), ("Official judge", OFFICIAL))):
    x0 = 0.02 + 0.0 * j
    y0 = 0.075 - 0.045 * j
    fig.lines.append(
        plt.Line2D([x0 + 0.008], [y0], marker="o", ms=6, mfc=colour, mec="none", transform=fig.transFigure, ls="none")
    )
    fig.text(x0 + 0.024, y0, name, fontsize=8.5, va="center")

save(fig, "fig3_records_line_tests")
print("ok fig3")

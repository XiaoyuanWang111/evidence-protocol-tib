"""Figure 3: which dimensions of the hidden-target cards match, on the 8 development tasks.

Panel A: the share of card judgments in which each dimension matches, under the two judges.
Panel B: the same shares under the official judge, by system, for the systems scored on all 8 tasks.

Input: data/fig3_hidden_dimensions.csv (build_data.py). The file also holds rows that the figure leaves out: one
revision scored on 3 tasks only, and a paired comparison on 6 tasks.
Output: figures/fig3_hidden_dimensions.png (300 dpi), .pdf

    python scripts/make_fig3_hidden_dimensions.py
"""

import csv
import os

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from fig_text import DATA, INK, INK2, OFFICIAL, SONNET, bare_axes, save, use_style
from matplotlib.colors import LinearSegmentedColormap

use_style()
with open(os.path.join(DATA, "fig3_hidden_dimensions.csv"), encoding="utf-8") as f:
    ROWS = list(csv.DictReader(f))
DIMS = [
    ("object", "Object"),
    ("scope", "Scope"),
    ("direction", "Direction"),
    ("core", "Core\nnumber"),
    ("full", "All four\n(full card)"),
]
SHORT = ["Object", "Scope", "Direction", "Core\nnumber", "All\nfour"]
judges = [r for r in ROWS if r["panel"] == "judges"]
systems = [r for r in ROWS if r["panel"] == "systems" and int(r["tasks"]) == 8]


def share(row, key):
    return 100.0 * int(row[key]) / int(row["n"])


fig = plt.figure(figsize=(7.2, 3.5))

ax = fig.add_axes([0.085, 0.205, 0.38, 0.60])
width = 0.36
for j, (row, colour) in enumerate(zip(judges, (SONNET, OFFICIAL), strict=True)):
    for i, (key, _) in enumerate(DIMS):
        x = i + (j - 0.5) * (width + 0.03)
        ax.bar(x, share(row, key), width=width, color=colour, edgecolor="none", zorder=2)
        ax.text(x, share(row, key) + 1.5, f"{share(row, key):.0f}", ha="center", va="bottom", fontsize=8.5)
ax.set_xticks(range(len(DIMS)))
ax.set_xticklabels([d[1] for d in DIMS], fontsize=8.5, linespacing=1.05)
ax.set_ylim(0, 100)
ax.set_yticks([0, 20, 40, 60, 80, 100])
ax.set_ylabel("Card judgments that match (%)")
ax.yaxis.grid(True)
ax.set_axisbelow(True)
ax.tick_params(axis="x", length=0)
bare_axes(ax)
fig.text(0.02, 0.975, "A. The two judges", fontsize=10.5, fontweight="bold", va="top")
for j, (row, colour) in enumerate(zip(judges, (SONNET, OFFICIAL), strict=True)):
    y = 0.895 - 0.045 * j
    fig.patches.append(plt.Rectangle((0.07, y - 0.012), 0.02, 0.024, transform=fig.transFigure, fc=colour, ec="none"))
    name = "Claude Sonnet 5.5" if "Sonnet" in row["group"] else "Official judge"
    fig.text(0.098, y, f"{name} ({int(row['n']):d} judgments)", fontsize=8.5, va="center")

bx = fig.add_axes([0.69, 0.205, 0.295, 0.60])
cmap = LinearSegmentedColormap.from_list("share", ["#e8eff8", OFFICIAL])
for r, row in enumerate(systems):
    y = len(systems) - 1 - r
    for c, (key, _) in enumerate(DIMS):
        value = share(row, key)
        bx.add_patch(plt.Rectangle((c + 0.04, y + 0.06), 0.92, 0.88, fc=cmap(value / 100.0), ec="none"))
        ink = "#ffffff" if value >= 62 else INK
        bx.text(c + 0.5, y + 0.60, f"{value:.0f}", ha="center", va="center", fontsize=9.5, fontweight="bold", color=ink)
        bx.text(
            c + 0.5, y + 0.27, f"{int(row[key]):d}/{int(row['n']):d}", ha="center", va="center", fontsize=6.8, color=ink
        )
bx.set_xlim(0, len(DIMS))
bx.set_ylim(0, len(systems))
bx.set_xticks([c + 0.5 for c in range(len(DIMS))])
bx.set_xticklabels(SHORT, fontsize=7, linespacing=1.0)
bx.xaxis.tick_top()
bx.set_yticks([len(systems) - 1 - r + 0.5 for r in range(len(systems))])
bx.set_yticklabels(
    [f"{row['group'].replace(' (two seeds)', '')}\n{int(row['runs']):d} runs" for row in systems],
    fontsize=8.3,
    linespacing=1.1,
)
bx.tick_params(length=0)
for side in bx.spines.values():
    side.set_visible(False)
fig.text(0.505, 0.975, "B. Official judge, by system", fontsize=10.5, fontweight="bold", va="top")
fig.text(0.985, 0.165, "Judgments that match (%), with counts", fontsize=8, color=INK2, va="top", ha="right")

save(fig, "fig3_hidden_dimensions")
print("ok fig3")

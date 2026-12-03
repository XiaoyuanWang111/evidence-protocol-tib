"""Figure 7: what the score rewards. The effect of the earlier version of the protocol on the benchmark's run score
and its parts (top), and the effect of the protocol and of the review round on sealed truth (bottom).

Input: data/fig7_score_and_truth.json (build_data.py).
Output: figures/fig7_score_and_truth.png (300 dpi), .pdf

    python scripts/make_fig7_score_and_truth.py
"""

import os

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from fig_text import DATA, FINAL, INK, INK2, bare_axes, estimate_with_interval, load_json, save, signed, use_style

use_style()
D = load_json(os.path.join(DATA, "fig7_score_and_truth.json"))
GREY = "#7a7a7a"
LABEL = {
    "total": "Run score",
    "code": "Items the scoring program checks by code",
    "judge": "Items the judge scores",
    "conclusion": "of these: items on the conclusion itself",
    "hidden": "Hidden target",
}

fig = plt.figure(figsize=(7.2, 4.6))
LEFT, WIDTH = 0.40, 0.40

ax = fig.add_axes([LEFT, 0.585, WIDTH, 0.335])
rows = D["tib"]
ys = list(range(len(rows) - 1, -1, -1))
ax.axvline(0, color=INK, lw=0.6, zorder=1)
for y, r in zip(ys, rows, strict=True):
    main = r["key"] == "total"
    ax.plot([r["lo"], r["hi"]], [y, y], color=INK, lw=0.9, zorder=3)
    ax.plot([r["mean"]], [y], marker="o", ms=6 if main else 5, mfc=FINAL if main else GREY, mec="none", zorder=4)
    estimate_with_interval(
        ax, (max(r["hi"], 0) + 0.75, y), signed(r["mean"]), f"[{signed(r['lo'])}, {signed(r['hi'])}]", 9, bold=main
    )
ax.set_yticks(ys)
ax.set_yticklabels([LABEL[r["key"]] for r in rows], fontsize=9)
ax.set_ylim(-0.6, len(rows) - 0.4)
ax.set_xlim(-3.2, 15.5)
ax.set_xticks([-2.5, 0, 2.5, 5, 7.5, 10])
ax.set_xticklabels(["$-$2.5", "0", "2.5", "5", "7.5", "10"])
ax.set_xlabel("Effect of the protocol on the run score (points)")
ax.xaxis.grid(True)
ax.set_axisbelow(True)
ax.tick_params(axis="y", length=0)
bare_axes(ax, left=False)
fig.text(0.02, 0.965, "Benchmark score", fontsize=10.5, fontweight="bold", va="top")

bx = fig.add_axes([LEFT, 0.105, WIDTH, 0.325])
truth = D["truth"]
bound = D["registered_upper_bound"]
entries = [("Protocol", t["measurement"], t["tasks"], t["protocol"], FINAL) for t in truth]
entries += [("Review round", t["measurement"], t["tasks"], t["review"], GREY) for t in truth]
ys = [6.2, 5.4, 4.6, 2.6, 1.8, 1.0]
for name, y in (("Effect of the protocol", 7.0), ("Effect of the review round", 3.4)):
    bx.text(-0.02, y, name, transform=bx.get_yaxis_transform(), ha="right", va="center", fontsize=9, fontstyle="italic")
bx.axvline(0, color=INK, lw=0.6, zorder=1)
bx.axvline(bound, color=INK, lw=0.8, ls=(0, (5, 3)), zorder=1)
bx.text(
    bound + 0.008,
    7.0,
    f"registered bound for the protocol: below {bound:.2f}",
    ha="left",
    va="center",
    fontsize=7.5,
    color=INK2,
)
labels = []
for y, (_, measure, tasks, (mean, lo, hi), colour) in zip(ys, entries, strict=True):
    bx.plot([lo, hi], [y, y], color=INK, lw=0.9, zorder=3)
    bx.plot([mean], [y], marker="o", ms=5.5, mfc=colour, mec="none", zorder=4)
    estimate_with_interval(
        bx,
        (max(hi, bound) + 0.012, y),
        signed(mean, 3),
        f"[{signed(lo, 3)}, {signed(hi, 3)}]",
        9,
        bold=False,
        surface="#ffffff",
    )
    labels.append(f"{measure} of the measure ({tasks:d} tasks)")
bx.set_yticks(ys)
bx.set_yticklabels(labels, fontsize=9)
bx.set_ylim(0.35, 7.45)
bx.set_xlim(-0.15, 0.36)
bx.set_xticks([-0.1, 0, 0.1, 0.2, 0.3])
bx.set_xticklabels(["$-$0.1", "0", "0.1", "0.2", "0.3"])
bx.set_xlabel("Effect on sealed truth (scale $-$1 to $+$1)")
bx.xaxis.grid(True)
bx.set_axisbelow(True)
bx.tick_params(axis="y", length=0)
bare_axes(bx, left=False)
fig.text(0.02, 0.485, "Sealed truth", fontsize=10.5, fontweight="bold", va="top")

save(fig, "fig7_score_and_truth")
print("ok fig7")

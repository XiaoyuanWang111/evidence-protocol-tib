"""Figure 6: the held-out confirmation of the final system in real runs, under the official judge.

Left: mean run score of the protocol (the control) and of the protocol with the records line (the final system),
one new seed per system. Right: the paired differences, final system - control, for the run score and its four parts,
with the two thresholds registered for them.

Input: data/fig6_heldout_confirmation.json (build_data.py; held-out aggregates only).
Output: figures/fig6_heldout_confirmation.png (300 dpi), .pdf

    python scripts/make_fig6_heldout_confirmation.py
"""

import os

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from fig_text import (
    DATA,
    FINAL,
    INK,
    INK2,
    PROTOCOL,
    bare_axes,
    estimate_with_interval,
    load_json,
    save,
    signed,
    use_style,
)

use_style()
D = load_json(os.path.join(DATA, "fig6_heldout_confirmation.json"))
arms = {a["key"]: a for a in D["arms"]}
paper = D["paper_claude_code"]
ROW = {
    "score": "Run score",
    "quality": "Quality (0 to 80)",
    "hidden": "Hidden target (0 to 10)",
    "yield": "Yield (0 to 10)",
    "penalty": "Penalty (0 to 10)",
}

fig = plt.figure(figsize=(7.2, 3.45))
ax = fig.add_axes([0.075, 0.30, 0.235, 0.665])
for x, key, colour in ((0, "control", PROTOCOL), (1, "final", FINAL)):
    a = arms[key]
    ax.bar(x, a["mean"], width=0.62, color=colour, edgecolor="none", zorder=2)
    ax.errorbar(
        x, a["mean"], yerr=[[a["mean"] - a["lo"]], [a["hi"] - a["mean"]]], color=INK, lw=0.9, capsize=3, zorder=4
    )
    ax.text(x, a["hi"] + 1.4, f"{a['mean']:.2f}", ha="center", va="bottom", fontsize=10.5, fontweight="bold")
    ax.text(
        x, 2.4, f"{a['runs']:d} runs", ha="center", va="bottom", fontsize=8, color="#ffffff" if key == "final" else INK
    )
ax.axhline(paper, color=INK, lw=0.8, ls=(0, (5, 3)), zorder=3)
ax.plot([-0.5, -0.12], [-33.5, -33.5], color=INK, lw=0.8, ls=(0, (5, 3)), clip_on=False)
ax.text(
    -0.02,
    -33.5,
    f"best system in the benchmark\npaper, same tasks: {paper:.2f}",
    ha="left",
    va="center",
    fontsize=8,
    color=INK2,
    linespacing=1.1,
    clip_on=False,
)
ax.set_xticks([0, 1])
ax.set_xticklabels(["Protocol", "Protocol +\nrecords line"], fontsize=9, linespacing=1.1)
ax.set_xlim(-0.55, 1.55)
ax.set_ylim(0, 100)
ax.set_yticks([0, 20, 40, 60, 80, 100])
ax.set_ylabel("Run score (0 to 100)")
ax.yaxis.grid(True)
ax.set_axisbelow(True)
ax.tick_params(axis="x", length=0)
bare_axes(ax)

bx = fig.add_axes([0.555, 0.30, 0.415, 0.665])
rows = D["paired"]
ys = list(range(len(rows) - 1, -1, -1))
bx.axvline(0, color=INK, lw=0.6, zorder=1)
for y, r in zip(ys, rows, strict=True):
    main = r["key"] == "score"
    bx.plot([r["lo"], r["hi"]], [y, y], color=INK, lw=0.9, zorder=3)
    bx.plot([r["mean"]], [y], marker="o", ms=6 if main else 5, mfc=FINAL if main else "#7a7a7a", mec="none", zorder=4)
    estimate_with_interval(
        bx,
        (max(r["hi"], r["mean"]) + 0.3, y),
        signed(r["mean"]),
        f"[{signed(r['lo'])}, {signed(r['hi'])}]",
        9 if main else 8.5,
        bold=main,
    )
# the two registered thresholds on these rows
y_score, y_hidden = ys[0], ys[[r["key"] for r in rows].index("hidden")]
bx.plot([2.5, 2.5], [y_score - 0.30, y_score + 0.30], color=INK, lw=0.9, ls=(0, (3, 2)), zorder=2)
bx.text(
    0.3,
    y_score + 0.36,
    "registered: mean at least +2.5\nand the interval above 0",
    ha="left",
    va="bottom",
    fontsize=7.5,
    color=INK2,
    linespacing=1.1,
    bbox={"fc": "#ffffff", "ec": "none", "pad": 1.0},
    zorder=5,
)
bx.plot([-1.5, 1.5], [y_hidden - 0.30, y_hidden - 0.30], color=INK, lw=0.9, ls=(0, (3, 2)), zorder=2)
for x in (-1.5, 1.5):
    bx.plot([x, x], [y_hidden - 0.37, y_hidden - 0.23], color=INK, lw=0.9, zorder=2)
bx.text(1.7, y_hidden - 0.30, r"registered: within $\pm$1.5", ha="left", va="center", fontsize=7.5, color=INK2)
bx.set_yticks(ys)
bx.set_yticklabels(
    [f"{ROW[r['key']]}\n{r['up']:d} tasks up, {r['down']:d} down" for r in rows], fontsize=8.3, linespacing=1.1
)
bx.set_ylim(-0.6, len(rows) - 0.05)
bx.set_xlim(-2.2, 11.2)
bx.set_xticks([-2, 0, 2, 4, 6])
bx.set_xlabel("Paired difference, final system $-$ control")
bx.xaxis.grid(True)
bx.set_axisbelow(True)
bx.tick_params(axis="y", length=0)
bare_axes(bx, left=False)

save(fig, "fig6_heldout_confirmation")
print("ok fig6")

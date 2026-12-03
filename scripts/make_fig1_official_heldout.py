"""Figure 1: run score by system on the 32 held-out tasks under the official judge, and the paired change that the
records line makes when it is added to finished runs.

Input: data/fig1_official_heldout.json (build_data.py; held-out aggregates only).
Output: figures/fig1_official_heldout.png (300 dpi), .pdf

    python scripts/make_fig1_official_heldout.py
"""

import os

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from fig_text import (
    BASELINE,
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
D = load_json(os.path.join(DATA, "fig1_official_heldout.json"))
systems = {s["key"]: s for s in D["systems"]}
paper = D["paper_same_32_tasks"]["Claude Code (best system in the paper)"]
LIGHT, MID = "#c5d9ef", "#5f8fc9"  # single seeds of the protocol, and of the protocol with the records line

BARS = [
    (0.0, "baseline", BASELINE, "one seed"),
    (1.5, "protocol_first_seed", LIGHT, "first\nseed"),
    (2.5, "protocol_second_seed", LIGHT, "second\nseed"),
    (3.5, "protocol", PROTOCOL, "both"),
    (5.0, "records_line_first_seed", MID, "first\nseed"),
    (6.0, "records_line_second_seed", MID, "second\nseed"),
    (7.0, "records_line", FINAL, "both"),
]
GROUPS = [
    ("Baseline", -0.38, 0.38),
    ("Protocol", 1.12, 3.88),
    ("Protocol + records line\n(line added to the finished runs)", 4.62, 7.38),
]

fig = plt.figure(figsize=(7.2, 3.7))
ax = fig.add_axes([0.085, 0.275, 0.46, 0.675])
for x, key, colour, _ in BARS:
    s = systems[key]
    both = key in ("baseline", "protocol", "records_line")
    ax.bar(x, s["mean"], width=0.76, color=colour, edgecolor="none", zorder=2)
    ax.errorbar(
        x, s["mean"], yerr=[[s["mean"] - s["lo"]], [s["hi"] - s["mean"]]], color=INK, lw=0.8, capsize=2.6, zorder=4
    )
    ax.text(
        x,
        s["hi"] + 1.3,
        f"{s['mean']:.2f}",
        ha="center",
        va="bottom",
        fontsize=8.5,
        fontweight="bold" if both else "normal",
    )
ax.axhline(paper, color=INK, lw=0.8, ls=(0, (5, 3)), zorder=3)
ax.text(
    -0.38,
    109.5,
    f"Dashed line: best system in the benchmark paper, {paper:.2f}",
    ha="left",
    va="top",
    fontsize=8,
    color=INK2,
    linespacing=1.15,
)
ax.set_xticks([b[0] for b in BARS])
ax.set_xticklabels([b[3] for b in BARS], fontsize=8, linespacing=1.05)
for label, xa, xb in GROUPS:
    ax.plot([xa, xb], [-21.0, -21.0], color=INK2, lw=0.6, clip_on=False)
    ax.text(
        (xa + xb) / 2,
        -23.5,
        label,
        ha="center",
        va="top",
        fontsize=8.5,
        fontweight="bold",
        linespacing=1.15,
        clip_on=False,
    )
ax.set_ylim(0, 110)
ax.set_yticks([0, 20, 40, 60, 80, 100])
ax.set_xlim(-0.62, 7.6)
ax.set_ylabel("Run score (0 to 100)")
ax.yaxis.grid(True)
ax.set_axisbelow(True)
ax.tick_params(axis="x", length=0)
bare_axes(ax)

bx = fig.add_axes([0.715, 0.275, 0.24, 0.675])
rows = D["records_line_change"]
ys = list(range(len(rows) - 1, -1, -1))
bx.axvline(0, color=INK, lw=0.6, zorder=1)
bx.axvline(1.5, color=INK, lw=0.8, ls=(0, (5, 3)), zorder=1)
bx.text(1.95, len(rows) - 0.38, "registered threshold +1.5", ha="left", va="center", fontsize=7.5, color=INK2)
for y, r in zip(ys, rows, strict=True):
    control = r["label"] == "Runs given no line"
    bx.plot([r["mean"] - r["se"], r["mean"] + r["se"]], [y, y], color=INK, lw=0.9, zorder=3)
    bx.plot(
        [r["mean"]],
        [y],
        marker="o",
        ms=5.5,
        mfc="#ffffff" if control else FINAL,
        mec=INK2 if control else FINAL,
        mew=0.9,
        zorder=4,
    )
    estimate_with_interval(
        bx,
        (r["mean"] + r["se"] + 0.35, y),
        signed(r["mean"]),
        f"(SE {r['se']:.2f})",
        8.2,
        bold=r["label"] == "All runs",
    )
bx.set_yticks(ys)
bx.set_yticklabels([f"{r['label']}\n({r['n']:d} runs)" for r in rows], fontsize=8, linespacing=1.05)
bx.set_ylim(-0.6, len(rows) - 0.05)
bx.set_xlim(-1.0, 12.6)
bx.set_xticks([0, 2, 4, 6])
bx.set_xlabel("Change in run score,\ncopy $-$ original", fontsize=9)
bx.xaxis.grid(True)
bx.set_axisbelow(True)
bx.tick_params(axis="y", length=0)
bare_axes(bx, left=False)

save(fig, "fig1_official_heldout")
print("ok fig1")

"""Figure 2: the four parts of the run score on the 32 held-out tasks under the official judge, by system.

Input: data/fig2_score_components.json (build_data.py; held-out aggregates only).
Output: figures/fig2_score_components.png (300 dpi), .pdf

    python scripts/make_fig2_score_components.py
"""

import os
from decimal import ROUND_HALF_UP, Decimal

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from fig_text import (
    BASELINE,
    DATA,
    FINAL,
    INK,
    PROTOCOL,
    bare_axes,
    estimate_with_interval,
    load_json,
    save,
    use_style,
)


def two(x):
    """x to two decimals with halves rounded away from zero, one rule for every number of the figure (8.625 -> 8.63)."""
    return str(Decimal(repr(x)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def signed(x):
    """two(x) with its sign and a true minus, and no negative zero."""
    s = two(abs(x))
    return ("−" if x < 0 and s != "0.00" else "+") + s


use_style()
D = load_json(os.path.join(DATA, "fig2_score_components.json"))
COLOUR = {"baseline": BASELINE, "protocol": PROTOCOL, "records_line": FINAL}
NAME = {"baseline": "Baseline", "protocol": "Protocol", "records_line": "Protocol + records line"}
TITLE = {"quality": "Quality", "hidden": "Hidden target", "yield": "Yield", "penalty": "Penalty"}
NOTE = {
    "quality": "scale 0 to 80",
    "hidden": "scale 0 to 10",
    "yield": "scale 0 to 10",
    "penalty": "subtracted; scale 0 to 10",
}
parts = [c for c in D["components"] if c["key"] in TITLE]

fig = plt.figure(figsize=(7.2, 3.6))
left, width, gap = 0.05, 0.197, 0.052
for j, key in enumerate(("baseline", "protocol", "records_line")):
    x0 = 0.05 + (0.0, 0.135, 0.27)[j]
    fig.patches.append(plt.Rectangle((x0, 0.945), 0.022, 0.026, transform=fig.transFigure, fc=COLOUR[key], ec="none"))
    fig.text(x0 + 0.03, 0.958, NAME[key], fontsize=9, va="center")
for i, c in enumerate(parts):
    ax = fig.add_axes([left + i * (width + gap), 0.37, width, 0.455])
    top = c["max"]
    for x, key in enumerate(("baseline", "protocol", "records_line")):
        b = c["bars"][key]
        ax.bar(x, b["mean"], width=0.7, color=COLOUR[key], edgecolor="none", zorder=2)
        ax.errorbar(
            x, b["mean"], yerr=[[b["mean"] - b["lo"]], [b["hi"] - b["mean"]]], color=INK, lw=0.8, capsize=2.6, zorder=4
        )
        ax.text(x, b["hi"] + 0.018 * top, two(b["mean"]), ha="center", va="bottom", fontsize=8.5)
    ax.set_title(f"{TITLE[c['key']]}\n", fontsize=10, fontweight="bold", loc="left", pad=2)
    ax.text(0.0, 1.035, NOTE[c["key"]], transform=ax.transAxes, fontsize=8, color="#4a4a4a", va="bottom")
    ax.set_xticks([])
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(0, top * 1.13)
    ax.set_yticks([top * t // 4 if top == 80 else 2 * t for t in range(5 if top == 80 else 6)])
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
    bare_axes(ax)
    d, r = c["protocol_minus_baseline"], c["records_line_minus_protocol"]
    for row, (prefix, estimate, interval, bold) in enumerate(
        (
            ("Protocol $-$ baseline", signed(d["mean"]), f"[{signed(d['lo'])}, {signed(d['hi'])}]", True),
            ("Records line", signed(r["mean"]), f"(SE {two(r['se'])})", False),
        )
    ):
        y = -0.16 - 0.26 * row
        ax.text(0.0, y, prefix, transform=ax.transAxes, fontsize=8, color="#4a4a4a", va="center")
        estimate_with_interval(
            ax, (0.0, y - 0.11), estimate, interval, 8.5, bold=bold, xycoords="axes fraction", va="center"
        )

save(fig, "fig2_score_components")
print("ok fig2")

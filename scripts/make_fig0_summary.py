"""Summary figure (front page): the protocol's effect on the score and on two measures of truth, side by side.

Three panels, each an estimate with its 95% interval and a line at zero:
    run score        protocol - baseline, official judge, 32 held-out tasks, paired by task (registered)
    hidden target    the same runs, the same pairing (descriptive)
    sealed truth     the protocol effect in the registered two-by-two test of the earlier version (development judge),
                     with the registered prediction, an effect below 0.15

Input: data/fig1_official_heldout.json, data/fig2_score_components.json, data/fig6_score_and_truth.json
(build_data.py; held-out aggregates only).
Output: figures/fig0_summary.png (300 dpi), .pdf

    python scripts/make_fig0_summary.py
"""

import os

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from fig_text import DATA, FINAL, INK, INK2, estimate_with_interval, load_json, save, signed, use_style

use_style()
F1 = load_json(os.path.join(DATA, "fig1_official_heldout.json"))
F2 = load_json(os.path.join(DATA, "fig2_score_components.json"))
F6 = load_json(os.path.join(DATA, "fig6_score_and_truth.json"))

score = F1["registered_differences_95ci"]["protocol - baseline"]
hidden = next(c for c in F2["components"] if c["key"] == "hidden")["protocol_minus_baseline"]
truth = next(r for r in F6["truth"] if r["measurement"] == "first version")["protocol"]
bound = F6["registered_upper_bound"]

PANELS = [
    ("Run score", "0 to 100 · official judge", (score[0], score[1], score[2]), (-6.0, 26.0), [0, 10, 20], None),
    (
        "Hidden target",
        "0 to 10 · same runs",
        (hidden["mean"], hidden["lo"], hidden["hi"]),
        (-2.6, 1.0),
        [-2, -1, 0, 1],
        None,
    ),
    ("Sealed truth", "−1 to +1 · earlier version", tuple(truth), (-0.16, 0.22), [-0.1, 0, 0.1, 0.2], bound),
]

fig = plt.figure(figsize=(7.2, 2.6))
lefts = (0.03, 0.365, 0.70)
for left, (title, sub, (est, lo, hi), xlim, ticks, limit) in zip(lefts, PANELS, strict=True):
    ax = fig.add_axes([left, 0.2, 0.27, 0.34])
    ax.axvline(0, color=INK2, lw=0.7, zorder=1)
    if limit is not None:
        # the dashed line stops below its label
        ax.axvline(limit, ymax=0.6, color=INK2, lw=0.8, ls=(0, (4, 3)), zorder=1)
        ax.text(
            limit,
            0.98,
            f"registered:\nbelow {limit:.2f}",
            ha="center",
            va="top",
            fontsize=7.5,
            color=INK2,
            transform=ax.get_xaxis_transform(),
            linespacing=1.1,
            bbox=dict(fc="white", ec="none", pad=0.5),
        )
    ax.plot([lo, hi], [0, 0], color=FINAL, lw=2.2, solid_capstyle="butt", zorder=2)
    ax.plot([est], [0], "o", color=FINAL, ms=7, zorder=3)
    digits = 3 if abs(est) < 0.1 else 2
    estimate_with_interval(
        fig,
        (left, 0.64),
        signed(est, digits),
        f"[{signed(lo, digits)}, {signed(hi, digits)}]",
        12,
        ha="left",
        va="bottom",
        xycoords="figure fraction",
    )
    ax.set_xlim(*xlim)
    ax.set_ylim(-0.6, 0.6)
    ax.set_xticks(ticks)
    ax.set_xticklabels([signed(t, 1 if isinstance(t, float) else 0) if t else "0" for t in ticks])
    ax.set_yticks([])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    fig.text(left, 0.9, title, ha="left", va="bottom", fontsize=11, fontweight="bold", color=INK)
    fig.text(left, 0.83, sub, ha="left", va="bottom", fontsize=8.5, color=INK2)
fig.text(
    0.03,
    0.03,
    "Effect of the protocol, with its 95% interval. The line at 0 is no effect.",
    ha="left",
    va="bottom",
    fontsize=8.5,
    color=INK2,
)

save(fig, "fig0_summary")
print("ok fig0")

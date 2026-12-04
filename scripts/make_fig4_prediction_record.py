"""Figure 4: the outcome of every prediction of the record, by test.

One row per test, one square per prediction: held, not held, or could not be read.

Input: data/predictions.csv (build_data.py).
Output: figures/fig4_prediction_record.png (300 dpi), .pdf

    python scripts/make_fig5_prediction_record.py
"""

import csv
import os

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from fig_text import DATA, HELD, INK, INK2, NOT_HELD, NOT_READ, save, use_style

use_style()
with open(os.path.join(DATA, "predictions.csv"), encoding="utf-8") as f:
    ROWS = list(csv.DictReader(f))
COLOUR = {"held": HELD, "not held": NOT_HELD, "not read": NOT_READ}

groups = {}
for row in ROWS:
    groups.setdefault(row["group"], {}).setdefault(row["test"], []).append(row["status"])
lines = []  # ("group", name) or ("test", name, statuses)
for group, tests in groups.items():
    lines.append(("group", group))
    lines += [("test", test, statuses) for test, statuses in tests.items()]

STEP, HEAD, GAP = 0.215, 0.30, 0.10  # inches per test row, per group heading, and before a group
height = sum(STEP if line[0] == "test" else HEAD + GAP for line in lines) + 0.75
fig = plt.figure(figsize=(7.2, height))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 7.2)
ax.set_ylim(0, height)
ax.axis("off")

SQUARE, PITCH, X0 = 0.125, 0.17, 5.25
y = height - 0.12
for line in lines:
    if line[0] == "group":
        y -= HEAD + GAP
        ax.text(0.12, y + 0.07, line[1], fontsize=9.5, fontweight="bold", va="center")
        ax.plot([0.12, 7.08], [y - 0.06, y - 0.06], color=INK, lw=0.5)
        continue
    _, test, statuses = line
    y -= STEP
    ax.text(0.12, y, test, fontsize=8.3, va="center")
    for i, status in enumerate(statuses):
        ax.add_patch(plt.Rectangle((X0 + i * PITCH, y - SQUARE / 2), SQUARE, SQUARE, fc=COLOUR[status], ec="none"))
    ax.text(
        7.08,
        y,
        f"{statuses.count('held'):d} of {len(statuses):d}",
        fontsize=8,
        va="center",
        ha="right",
        color=INK2,
    )

count = {s: sum(row["status"] == s for row in ROWS) for s in COLOUR}
x = 0.12
for status, name in (("held", "held"), ("not held", "not held"), ("not read", "could not be read")):
    ax.add_patch(plt.Rectangle((x, 0.21), SQUARE, SQUARE, fc=COLOUR[status], ec="none"))
    ax.text(x + 0.19, 0.275, f"{name}: {count[status]:d}", fontsize=8.5, va="center")
    x += 1.25
ax.text(7.08, 0.275, "at the end of a row: predictions that held", fontsize=8, va="center", ha="right", color=INK2)

save(fig, "fig4_prediction_record")
print("ok fig4", len(ROWS), count)

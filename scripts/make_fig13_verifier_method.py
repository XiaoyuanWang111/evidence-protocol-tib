"""Verifier figure (front page): the path of one finding through the verifier across runs, in the order the code runs it.

Main path: the input, the model step, the test on data, the decision. Beside it: the domain step, which chooses the
grouping columns before the rule runs, the control that refuted shares are read against, and the contrast rule. No
data: the boxes are those of code/verifier/ (code/verifier/README.md), and every number in the figure is a constant
read here from the rule's code. The forest plot inside the test is schematic.
Output: figures/fig13_verifier_method.png (300 dpi), .pdf

    python scripts/make_fig13_verifier_method.py
"""

import ast
import os

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from fig_text import BASELINE, FINAL, INK, INK2, ROOT, save, use_style
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

RULE_CODE = os.path.join(ROOT, "code", "verifier", "rule")


def module_constants(name):
    """{name: value} of the assignments at the top level of one module of the rule (read, not imported); a value
    that is not a literal is kept as its syntax tree."""
    with open(os.path.join(RULE_CODE, name), encoding="utf-8") as f:
        tree = ast.parse(f.read())
    out = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            pairs = [(target, node.value)]
            if isinstance(target, ast.Tuple) and isinstance(node.value, ast.Tuple):
                pairs = list(zip(target.elts, node.value.elts, strict=True))
            for name_node, value in pairs:
                if isinstance(name_node, ast.Name):
                    try:
                        out[name_node.id] = ast.literal_eval(value)
                    except ValueError:
                        out[name_node.id] = value
    return out


def rule_constants():
    """The constants the figure states, from refute_rule.py and contrast_rule.py."""
    rule, contrast = module_constants("refute_rule.py"), module_constants("contrast_rule.py")
    (call,) = contrast["CANDIDATES"].elts  # [contrast_rule(alpha, c_w)]: the contrast rule of every reading
    alpha_c, c_w = (ast.literal_eval(arg) for arg in call.args)
    return {
        "alpha": rule["RULE"]["alpha"],
        "rows": rule["MIN_LEVEL_N"],
        "replicates": rule["B_BOOT"],
        "z_crude": contrast["Z_CRUDE"],
        "alpha_contrast": alpha_c,
        "z_within": c_w,
    }


K = rule_constants()
use_style()

WIDTH, HEIGHT = 7.2, 5.02
fig = plt.figure(figsize=(WIDTH, HEIGHT))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, WIDTH)
ax.set_ylim(0, HEIGHT)
ax.axis("off")

HEAD_H = 0.3
BODY, SMALL = 9.5, 9
STEP = 0.215  # one line of body text
ADD_FILL, CONTROL_FILL = "#eaf1f9", "#f2f2f2"
ROUND = "round,pad=0,rounding_size=0.07"


def arrow(start, end, color=INK2):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=11, color=color, lw=1.0))


def main_box(x, top, w, h, title):
    """A step of the main path: white body, a head band in the final system's blue."""
    ax.add_patch(FancyBboxPatch((x, top - h), w, h, boxstyle=ROUND, fc="white", ec=FINAL, lw=1.2))
    ax.add_patch(FancyBboxPatch((x, top - HEAD_H), w, HEAD_H, boxstyle=ROUND, fc=FINAL, ec=FINAL, lw=1.2))
    ax.text(
        x + w / 2, top - HEAD_H / 2, title, ha="center", va="center", fontsize=10.5, fontweight="bold", color="white"
    )


def side_box(x, top, w, h, title, kind):
    """An addition (dashed, light blue) or the control (grey), with its title inside the box."""
    if kind == "addition":
        style, color = dict(fc=ADD_FILL, ec=FINAL, lw=1.0, ls=(0, (4, 2))), FINAL
    else:
        style, color = dict(fc=CONTROL_FILL, ec=BASELINE, lw=0.8), INK2
    ax.add_patch(FancyBboxPatch((x, top - h), w, h, boxstyle=ROUND, **style))
    ax.text(x + 0.14, top - 0.2, title, ha="left", va="center", fontsize=10, fontweight="bold", color=color)


def lines(x, top, rows, size=BODY, step=STEP, ha="left", color=INK):
    """Rows of text from top downwards, one step apart."""
    for i, row in enumerate(rows):
        ax.text(x, top - i * step, row, ha=ha, va="top", fontsize=size, color=color)


# ---------------------------------------------------------------- geometry
LEFT, LEFT_END = 0.1, 4.6  # the main path
SIDE, SIDE_END = 4.96, 7.1  # the parts beside it
ROW_TOP, ROW_H = HEIGHT - 0.08, 1.04  # row 1: the input, the model step
TEST_TOP, TEST_H = ROW_TOP - ROW_H - 0.32, 1.92  # the test on data
END_TOP, END_H = TEST_TOP - TEST_H - 0.3, 1.2  # the decision and the contrast rule
ENTERS_W = 1.38
MODEL_X = LEFT + ENTERS_W + 0.32
DECISION_END = 2.86
CONTRAST_X = 3.22

# ---------------------------------------------------------------- 1 the input
main_box(LEFT, ROW_TOP, ENTERS_W, ROW_H, "1  Input")
body_mid = ROW_TOP - HEAD_H - (ROW_H - HEAD_H) / 2
lines(LEFT + ENTERS_W / 2, body_mid + STEP, ["a finding's text", "and the task's table"], ha="center")
arrow((LEFT + ENTERS_W + 0.03, body_mid), (MODEL_X - 0.03, body_mid))

# ---------------------------------------------------------------- 2 the model step
MODEL_W = LEFT_END - MODEL_X
main_box(MODEL_X, ROW_TOP, MODEL_W, ROW_H, "2  Model step")
lines(
    MODEL_X + 0.16,
    ROW_TOP - HEAD_H - 0.08,
    [r"writes $\mathtt{effect(df)}$: the finding's effect", "on any subset of rows"],
)
lines(MODEL_X + 0.16, ROW_TOP - ROW_H + 0.08 + 0.15, ["when it cannot: not decided"], color=INK2)
x_23 = MODEL_X + MODEL_W / 2
arrow((x_23, ROW_TOP - ROW_H - 0.02), (x_23, TEST_TOP + 0.02))

# ---------------------------------------------------------------- 3 the test on data
main_box(LEFT, TEST_TOP, LEFT_END - LEFT, TEST_H, "3  Test on data")
TEXT_X = 1.8
lines(
    TEXT_X,
    TEST_TOP - HEAD_H - 0.12,
    [
        rf"each grouping column: $K$ levels $k$, $n_k\geq {K['rows']}$",
        rf"effect $\theta_k$;  $se_k$: bootstrap, {K['replicates']} replicates",
        r"$w_k=1/se_k^2$,   $\bar\theta=\Sigma_k w_k\theta_k\,/\,\Sigma_k w_k$",
        r"$Q=\Sigma_k w_k\,(\theta_k-\bar\theta)^2$,   $p_Q$ from $\chi^2_{K-1}$",
        r"$m$ usable columns:   $p=\min(1,\ m\cdot\min\ p_Q)$",
    ],
    step=0.285,
)

# the schematic: four levels of one grouping column, each effect with its interval, and the pooled effect
sk_x0, sk_x1 = LEFT + 0.12, 1.6
sk_y0, sk_y1 = TEST_TOP - TEST_H + 0.1, TEST_TOP - HEAD_H - 0.08
sketch = fig.add_axes([sk_x0 / WIDTH, sk_y0 / HEIGHT, (sk_x1 - sk_x0) / WIDTH, (sk_y1 - sk_y0) / HEIGHT])
sketch.axis("off")
effects, half_widths = [0.5, 0.62, 1.15, 0.42], [0.2, 0.22, 0.22, 0.18]
weights = [1 / h**2 for h in half_widths]
mean = sum(w * t for w, t in zip(weights, effects, strict=True)) / sum(weights)
rows_top, rows_bottom = 0.0, len(effects)
sketch.set_xlim(-0.55, 1.45)
sketch.set_ylim(rows_bottom + 0.55, rows_top - 0.75)
sketch.plot([0, 0], [rows_top, rows_bottom], color=BASELINE, lw=0.8)
sketch.plot([mean, mean], [rows_top, rows_bottom], color=FINAL, lw=1.0, ls=(0, (3, 2)))
for i, (t, h) in enumerate(zip(effects, half_widths, strict=True)):
    y = i + 0.5
    sketch.plot([t - h, t + h], [y, y], color=INK2, lw=1.0, solid_capstyle="butt")
    sketch.plot(t, y, "o", ms=4.2, color=INK)
    sketch.text(-0.12, y, rf"$\theta_{i + 1}$", ha="right", va="center", fontsize=SMALL)
sketch.text(mean, rows_top - 0.12, r"$\bar\theta$", ha="center", va="bottom", fontsize=BODY, color=FINAL)
sketch.text(0, rows_bottom + 0.1, "0", ha="center", va="top", fontsize=8, color=INK2)

# ---------------------------------------------------------------- 4 the decision
main_box(LEFT, END_TOP, DECISION_END - LEFT, END_H, "4  Decision")
decisions = [
    ("refuted", rf"$p<{K['alpha']:g}$"),
    ("kept", rf"$p\geq {K['alpha']:g}$"),
    ("not decided", "no usable column"),
]
row_top = END_TOP - HEAD_H - 0.13
for i, (word, condition) in enumerate(decisions):
    y = row_top - i * 0.24
    ax.text(LEFT + 0.18, y, word, ha="left", va="top", fontsize=BODY, fontweight="bold", color=INK)
    ax.text(LEFT + 1.22, y, condition, ha="left", va="top", fontsize=BODY, color=INK)
x_34 = LEFT + (DECISION_END - LEFT) / 2
arrow((x_34, TEST_TOP - TEST_H - 0.02), (x_34, END_TOP + 0.02))

# ---------------------------------------------------------------- the domain step, before the rule
domain_bottom = TEST_TOP - 0.62
side_box(SIDE, ROW_TOP, SIDE_END - SIDE, ROW_TOP - domain_bottom, "Domain step", "addition")
lines(
    SIDE + 0.14,
    ROW_TOP - 0.44,
    [
        "reads the grouping columns'",
        "names (in some tests also a",
        "description of the study) and",
        "labels each processing,",
        "substantive or unknown; the",
        "rule tests the processing",
        "columns",
    ],
    step=0.22,
)
y_domain = TEST_TOP - HEAD_H - 0.2
arrow((SIDE - 0.02, y_domain), (LEFT_END + 0.02, y_domain), color=FINAL)

# ---------------------------------------------------------------- the control
control_top = domain_bottom - 0.24
control_bottom = TEST_TOP - TEST_H
side_box(SIDE, control_top, SIDE_END - SIDE, control_top - control_bottom, "Control", "control")
lines(SIDE + 0.14, control_top - 0.44, ["the test on a random grouping", "with the same level sizes"], step=0.25)
y_control = control_top - 0.56
arrow((LEFT_END + 0.02, y_control), (SIDE - 0.02, y_control))

# ---------------------------------------------------------------- the contrast rule
side_box(CONTRAST_X, END_TOP, SIDE_END - CONTRAST_X, END_H, "Contrast rule", "addition")
lines(
    CONTRAST_X + 0.14,
    END_TOP - 0.47,
    [r"effect on all rows, $\theta_{\rm crude}$,", r"against $\bar\theta$;  $d=\theta_{\rm crude}-\bar\theta$"],
    step=0.28,
)
CONDITIONS_X = 5.0
lines(CONDITIONS_X, END_TOP - 0.13, ["refutes when all hold:"])
lines(
    CONDITIONS_X,
    END_TOP - 0.42,
    [
        rf"$\theta_{{\rm crude}}\,/\,se_{{\rm crude}}\geq {K['z_crude']:g}$",
        rf"$\min(1,\ m\,[1-\Phi(d\,/\,se_d)])\leq {K['alpha_contrast']:g}$",
        rf"$\bar\theta\,\sqrt{{\Sigma_k w_k}}<{K['z_within']:g}$",
    ],
    step=0.25,
)
x_3c = (CONTRAST_X + LEFT_END) / 2
arrow((x_3c, TEST_TOP - TEST_H - 0.02), (x_3c, END_TOP + 0.02), color=FINAL)
y_refuted = row_top - 0.08
arrow((CONTRAST_X - 0.02, y_refuted), (DECISION_END + 0.02, y_refuted), color=FINAL)

save(fig, "fig13_verifier_method")
print("ok fig13")

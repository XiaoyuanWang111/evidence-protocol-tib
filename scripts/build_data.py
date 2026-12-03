"""Build the data files that the figure scripts read, and the table of predictions.

Every number is copied by code from a readout file in sources/. Where no file holds a number, it is a constant
reported from the experiment's log (no readout in this repository), and the script cross-checks every such constant
that a file also holds and stops on any difference. Held-out numbers are aggregates only (no task name, no per-task
or per-run value anywhere).

The readout files and the checks below use the as-run names under which the systems and the tests ran
(sources/README.md lists them). The files written to data/ use plain names. The 102 predictions of the record (101
registered, and the held-out stage of a revision that was not run, with no criteria set) are built here from the
readouts under their as-run names; prediction_text.json states each of them in plain words, and the script checks
that the plain wording has the same status and every number before it writes data/predictions.csv.

The verifier across runs has its own record of registered predictions, read from sources/verifier_predictions.json:
the script states each of them in plain words from its fields and writes data/predictions_verifier.csv. Its figures,
fig10_verifier_across_runs.json, fig11_contrast_rule.json and fig12_domain_evidence.json, copy their numbers from the
other sources/verifier_*.json files.

Inputs: sources/ and scripts/prediction_text.json.
Outputs, in data/: fig1_official_heldout.json, fig2_score_components.json, fig3_hidden_dimensions.csv,
         fig4_records_line_tests.csv, fig6_heldout_confirmation.json, fig7_score_and_truth.json,
         fig9_choosing_among_runs.json, fig10_verifier_across_runs.json, fig11_contrast_rule.json,
         fig12_domain_evidence.json, predictions.csv, predictions_verifier.csv

    python scripts/build_data.py
"""

import csv
import json
import math
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
SRC = os.path.join(ROOT, "sources")


def js(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def close(a, b, tol, what):
    assert abs(a - b) <= tol, (what, a, b)


heldout = js(os.path.join(SRC, "heldout_official_scores.json"))
heldout_copies_official = js(os.path.join(SRC, "records_line_heldout_copies_official.json"))
with open(os.path.join(SRC, "records_line_heldout_copies_official.txt"), encoding="utf-8") as f_official:
    heldout_copies_official_text = f_official.read()


def find_in_official_copies(pattern):
    m = re.search(pattern, heldout_copies_official_text)
    assert m, pattern
    return [float(x) for x in m.groups()]


# ---------------- figure 1: official judge, 32 held-out tasks
SYS = [
    ("baseline_seed_0", "Baseline", 1),
    ("protocol_seed_1", "Protocol, first seed", 1),
    ("protocol_seed_2", "Protocol, second seed", 1),
    ("protocol_two_seeds", "Protocol, both seeds", 2),
    ("records_line_seed_1", "Protocol + records line, first seed", 1),
    ("records_line_seed_2", "Protocol + records line, second seed", 1),
    ("records_line_two_seeds", "Protocol + records line, both seeds", 2),
]
# the keys of the readout files, and the plain keys the data files use
PLAIN = {
    "baseline_seed_0": "baseline",
    "protocol_seed_1": "protocol_first_seed",
    "protocol_seed_2": "protocol_second_seed",
    "protocol_two_seeds": "protocol",
    "records_line_seed_1": "records_line_first_seed",
    "records_line_seed_2": "records_line_second_seed",
    "records_line_two_seeds": "records_line",
}
# the means as registered; the readout file must agree with each
REGISTERED_MEANS = {
    "baseline_seed_0": 59.84,
    "protocol_seed_1": 78.61,
    "protocol_seed_2": 79.83,
    "protocol_two_seeds": 79.22,
    "records_line_seed_1": 84.42,
    "records_line_seed_2": 84.15,
    "records_line_two_seeds": 84.28,
}
for k, v in REGISTERED_MEANS.items():
    close(heldout["systems"][k]["score"]["mean"], v, 0.005 + 1e-9, "log mean " + k)
REGISTERED_DIFF = {
    "protocol_two_seeds_minus_baseline": (19.38, 16.97, 21.88),
    "protocol_seed_1_minus_baseline": (18.77, 15.88, 21.81),
    "protocol_seed_2_minus_baseline": (19.99, 17.42, 22.57),
}  # the registered readouts (same bootstrap)
for k, (m, lo, hi) in REGISTERED_DIFF.items():
    d = heldout["paired"][k]["score"]
    for a, b in ((d["mean"], m), (d["lo"], lo), (d["hi"], hi)):
        close(a, b, 0.005 + 1e-9, "registered difference " + k)
for k, v in (("quality", (19.06, 17.34, 20.74)), ("hidden", (-0.98, -2.03, 0.12)), ("yield", (1.22, 0.72, 1.72))):
    d = heldout["paired"]["protocol_two_seeds_minus_baseline"][k]
    for a, b in zip((d["mean"], d["lo"], d["hi"]), v, strict=False):
        close(a, b, 0.005 + 1e-9, "registered part " + k)
official_run = find_in_official_copies(
    r"prediction 1: run score copy - original, mean over 64 runs ([+-][\d.]+) \(SE ([\d.]+); (\d+) up, (\d+) down\)"
)
official_no_line = find_in_official_copies(
    r"prediction 2 \(drift check\): the (\d+) runs without a records line, "
    r"run score copy - original: mean ([+-][\d.]+) \(SE ([\d.]+)\)"
)
official_seed_1 = find_in_official_copies(
    r"seed s1 \(32 runs\): official mean run score original ([\d.]+), copy ([\d.]+), diff ([+-][\d.]+) \(SE ([\d.]+)\)"
)
official_seed_2 = find_in_official_copies(
    r"seed s2 \(32 runs\): official mean run score original ([\d.]+), copy ([\d.]+), diff ([+-][\d.]+) \(SE ([\d.]+)\)"
)
official_with_line = find_in_official_copies(
    r"runs with at least one records line \((\d+)\): run score diff ([+-][\d.]+) \(SE ([\d.]+)\)"
)
close(official_run[0], heldout_copies_official["run_score_change_mean"], 1e-4, "official copies, run score")
close(official_run[0], heldout["check"]["official_copies_run_level"]["mean"], 1e-4, "run-level check, mean")
close(official_run[1], heldout["check"]["official_copies_run_level"]["se"], 1e-4, "run-level check, SE")
fig1 = {
    "about": (
        "Official judge, 32 held-out tasks. Means over tasks with 95% percentile bootstrap intervals over tasks "
        "(scripts/run_readouts/heldout_official_scores.py: 10,000 task resamples, two seeds averaged per task first). "
        "records_line_change: paired run-score change of a copy with the records line against its original, "
        "mean and SE over runs, as printed by the registered readout."
    ),
    "n_tasks": 32,
    "systems": [
        {
            "key": PLAIN[k],
            "label": lab,
            "seeds": ns,
            "runs": 32 * ns,
            **{x: heldout["systems"][k]["score"][x] for x in ("mean", "lo", "hi")},
        }
        for k, lab, ns in SYS
    ],
    "paper_same_32_tasks": {
        "Claude Code (best system in the paper)": 60.68,
        "OpenScience (paper)": 59.45,
    },
    "registered_differences_95ci": {
        "protocol - baseline": list(REGISTERED_DIFF["protocol_two_seeds_minus_baseline"]),
        "protocol - best system in the paper": [18.53, 16.29, 20.68],
    },
    "records_line_change": [
        {
            "label": "All runs",
            "n": 64,
            "mean": official_run[0],
            "se": official_run[1],
            "up": int(official_run[2]),
            "down": int(official_run[3]),
        },
        {"label": "First seed", "n": 32, "mean": official_seed_1[2], "se": official_seed_1[3]},
        {"label": "Second seed", "n": 32, "mean": official_seed_2[2], "se": official_seed_2[3]},
        {
            "label": "Runs given a line",
            "n": int(official_with_line[0]),
            "mean": official_with_line[1],
            "se": official_with_line[2],
        },
        {
            "label": "Runs given no line",
            "n": int(official_no_line[0]),
            "mean": official_no_line[1],
            "se": official_no_line[2],
        },
    ],
    "records_line_change_task_level_95ci": {
        k: heldout["paired"]["records_line_two_seeds_minus_protocol_two_seeds"]["score"][k]
        for k in ("mean", "lo", "hi", "se")
    },
}
with open(os.path.join(DATA, "fig1_official_heldout.json"), "w", encoding="utf-8", newline="\n") as f:
    json.dump(fig1, f, indent=1)

# ---------------- figure 2: score components
COMP = [
    ("quality", "Quality", 80),
    ("hidden", "Hidden target", 10),
    ("yield", "Yield", 10),
    ("penalty", "Penalty (subtracted)", 10),
    ("score", "Run score", 100),
]
official_copies_parts = {}
for k, _, _ in COMP:
    m = re.search(
        rf"\n\s+{k}\s+original\s+([\d.]+)\s+copy\s+([\d.]+)\s+diff\s+([+-][\d.]+) \(SE ([\d.]+)\)",
        heldout_copies_official_text,
    )
    assert m, k
    official_copies_parts[k] = [float(x) for x in m.groups()]
    close(
        official_copies_parts[k][0],
        heldout["systems"]["protocol_two_seeds"][k]["mean"],
        1e-3,
        "official copies, original " + k,
    )
    close(
        official_copies_parts[k][1],
        heldout["systems"]["records_line_two_seeds"][k]["mean"],
        1e-3,
        "official copies, copy " + k,
    )
fig2 = {
    "about": (
        "Official judge, 32 held-out tasks; run score = quality + hidden target + yield - penalty. Bars: means over "
        "tasks with 95% bootstrap intervals over tasks. protocol_minus_baseline: paired by task with its 95% "
        "interval (registered for quality, hidden target and yield; the penalty difference was computed for this "
        "file). records_line_minus_protocol: copy minus original with its SE over the 64 runs."
    ),
    "systems": [
        ("baseline", "Baseline"),
        ("protocol", "Protocol"),
        ("records_line", "Protocol + records line"),
    ],
    "components": [
        {
            "key": k,
            "label": lab,
            "max": mx,
            "bars": {
                PLAIN[s]: {x: heldout["systems"][s][k][x] for x in ("mean", "lo", "hi")}
                for s in ("baseline_seed_0", "protocol_two_seeds", "records_line_two_seeds")
            },
            "protocol_minus_baseline": {
                x: heldout["paired"]["protocol_two_seeds_minus_baseline"][k][x] for x in ("mean", "lo", "hi")
            },
            "records_line_minus_protocol": {"mean": official_copies_parts[k][2], "se": official_copies_parts[k][3]},
        }
        for k, lab, mx in COMP
    ],
}
with open(os.path.join(DATA, "fig2_score_components.json"), "w", encoding="utf-8", newline="\n") as f:
    json.dump(fig2, f, indent=1)


# ---------------- figure 3: card dimensions on the 8 development tasks
def derive(pct, n, dec):
    ks = [k for k in range(n + 1) if round(100.0 * k / n, dec) == pct or f"{100.0 * k / n:.{dec}f}" == f"{pct:.{dec}f}"]
    assert len(ks) == 1, (pct, n, ks)
    return ks[0]


# the source of a constant that no readout file holds
FROM_THE_LOG = "reported from the experiment's log; no readout in this repository"
rows3 = []
# all development-task card judgments, reported from the experiment's log (percentages with one decimal)
for judge, runs, n, vals in (
    ("Claude Sonnet 5.5", 123, 246, (9.8, 48.0, 42.3, 85.0, 56.9, 57.3, 11.0)),
    ("Official (GLM-5.1)", 43, 86, (55.8, 18.6, 25.6, 84.9, 79.1, 72.1, 58.1)),
):
    k = [derive(v, n, 1) for v in vals]
    assert k[0] + k[1] + k[2] == n
    rows3.append(
        {
            "panel": "judges",
            "group": judge,
            "tasks": 8,
            "runs": runs,
            "n": n,
            "full": k[0],
            "half": k[1],
            "none": k[2],
            "object": k[3],
            "scope": k[4],
            "direction": k[5],
            "core": k[6],
            "source": FROM_THE_LOG + " (counts derived from its percentages; each derivation has one solution)",
        }
    )
# the official judge by system, reported from the experiment's log (percentages without decimals)
SYSTEMS_8_TASKS = (
    ("Baseline", 8, 16, (50, 25, 25, 100, 81, 75, 50)),
    ("Protocol (two seeds)", 16, 32, (44, 22, 34, 75, 72, 62, 47)),
    ("Plain-values revision", 8, 16, (50, 25, 25, 81, 75, 69, 56)),
    ("Main-phenomena revision", 8, 16, (75, 6, 19, 88, 88, 81, 75)),
    ("Value-blocks revision (3 tasks)", 3, 6, (100, 0, 0, 100, 100, 100, 100)),
)
tot = [0] * 7
for lab, runs, n, vals in SYSTEMS_8_TASKS:
    k = [derive(v, n, 0) for v in vals]
    assert k[0] + k[1] + k[2] == n, lab
    tot = [a + b for a, b in zip(tot, k, strict=False)]
    rows3.append(
        {
            "panel": "systems",
            "group": lab,
            "tasks": 8 if runs >= 8 else 3,
            "runs": runs,
            "n": n,
            "full": k[0],
            "half": k[1],
            "none": k[2],
            "object": k[3],
            "scope": k[4],
            "direction": k[5],
            "core": k[6],
            "source": FROM_THE_LOG + " (counts derived from its percentages)",
        }
    )
off = next(r for r in rows3 if r["group"] == "Official (GLM-5.1)")
assert tot == [
    off[x] for x in ("full", "half", "none", "object", "scope", "direction", "core")
], tot  # the systems add up to the judge row
# readout kit_records_revision_official.json: the same 6 development tasks, official judge
kit_official = js(os.path.join(SRC, "kit_records_revision_official.json"))
for key, lab in (
    ("kit_records_revision", "Kit-records revision"),
    ("control", "Protocol, control in the same setup"),
    ("baseline_seed_0", "Baseline"),
    ("protocol_seed_0", "Protocol, first seed"),
    ("protocol_seed_3", "Protocol, second seed"),
):
    cards = [c for t in kit_official["tasks"] for c in kit_official["rows"][t][key]["cards"]]
    cnt = {
        "full": sum(c["level"] >= 0.99 for c in cards),
        "half": sum(0.49 <= c["level"] < 0.99 for c in cards),
        "none": sum(c["level"] < 0.49 for c in cards),
    }
    dm = {
        d: sum(c["dims"][d + "_match" if d != "core" else "core_quantity_match"] is True for c in cards)
        for d in ("object", "scope", "direction", "core")
    }
    for d, nm in (
        ("object", "object_match"),
        ("scope", "scope_match"),
        ("direction", "direction_match"),
        ("core", "core_quantity_match"),
    ):
        close(
            100.0 * dm[d] / len(cards), kit_official["dims"][key][nm], 1e-6, "kit_records_revision_official dims " + key
        )
    rows3.append(
        {
            "panel": "six_tasks",
            "group": lab,
            "tasks": 6,
            "runs": 6,
            "n": len(cards),
            **cnt,
            **dm,
            "source": "sources/kit_records_revision_official.json",
        }
    )
with open(os.path.join(DATA, "fig3_hidden_dimensions.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows3[0].keys()))
    w.writeheader()
    w.writerows(rows3)

# ---------------- figure 4: the records line across judges and task sets
dev_copies = js(os.path.join(SRC, "records_line_development_copies.json"))


def mse(xs):
    m = sum(xs) / len(xs)
    return m, math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1) / len(xs))


d_all = [r["after"] - r["before"] for r in dev_copies["runs"]]
d_no = [r["after"] - r["before"] for r in dev_copies["runs"] if r["lines"] == 0]
m_all, se_all = mse(d_all)
m_no, se_no = mse(d_no)
close(m_all, dev_copies["run_score_change_mean"], 1e-9, "development copies, run score")
close(se_all, dev_copies["run_score_change_se"], 1e-9, "development copies, run score SE")
close(m_no, dev_copies["no_line_run_score_change_mean"], 1e-9, "development copies, no-line runs")
close(se_no, 0.7901, 5e-5, "development copies, no-line runs SE")
heldout_copies_sonnet = js(os.path.join(SRC, "records_line_heldout_copies_sonnet.json"))
close(heldout_copies_sonnet["run_score_change_mean"], 3.8359, 5e-5, "held-out copies under Sonnet, run score")
close(heldout_copies_sonnet["run_score_change_se"], 0.7451, 5e-5, "held-out copies under Sonnet, run score SE")
close(
    heldout_copies_sonnet["no_line_run_score_change_mean"], -1.2000, 5e-5, "held-out copies under Sonnet, no-line runs"
)
kit_screen = js(os.path.join(SRC, "kit_records_revision_screen.json"))
kit_screen_run = kit_screen["differences"]["control copies - control originals | run"]
kit_screen_hidden = kit_screen["differences"]["control copies - control originals | hidden"]
rows4 = [
    {
        "test": "development copies",
        "tasks": "development",
        "judge": "Claude Sonnet 5.5",
        "unit": "runs",
        "n": 48,
        "run_mean": m_all,
        "run_se": se_all,
        "hidden_mean": dev_copies["hidden_target_change_mean"],
        "hidden_se": 0.1333,
        "ctl_n": len(d_no),
        "ctl_mean": m_no,
        "ctl_se": se_no,
        "source": "sources/records_line_development_copies.json; the SE of the hidden target is " + FROM_THE_LOG,
    },
    {
        "test": "held-out copies",
        "tasks": "held-out",
        "judge": "Claude Sonnet 5.5",
        "unit": "runs",
        "n": 64,
        "run_mean": heldout_copies_sonnet["run_score_change_mean"],
        "run_se": heldout_copies_sonnet["run_score_change_se"],
        "hidden_mean": heldout_copies_sonnet["hidden_target_change_mean"],
        "hidden_se": 0.1670,
        "ctl_n": heldout_copies_sonnet["no_line_runs"],
        "ctl_mean": heldout_copies_sonnet["no_line_run_score_change_mean"],
        "ctl_se": 1.5224,
        "source": (
            "sources/records_line_heldout_copies_sonnet.json; the SEs of the hidden target and of the control are "
            + FROM_THE_LOG
        ),
    },
    {
        "test": "development copies, later runs",
        "tasks": "development",
        "judge": "Claude Sonnet 5.5",
        "unit": "tasks (2 judge passes averaged)",
        "n": 8,
        "run_mean": kit_screen_run["mean"],
        "run_se": kit_screen_run["se"],
        "hidden_mean": kit_screen_hidden["mean"],
        "hidden_se": kit_screen_hidden["se"],
        "ctl_n": "",
        "ctl_mean": "",
        "ctl_se": "",
        "source": "sources/kit_records_revision_screen.json",
    },
    {
        "test": "held-out copies",
        "tasks": "held-out",
        "judge": "Official (GLM-5.1)",
        "unit": "runs",
        "n": 64,
        "run_mean": official_run[0],
        "run_se": official_run[1],
        "hidden_mean": heldout_copies_official["hidden_target_change_mean"],
        "hidden_se": find_in_official_copies(
            r"prediction 3: hidden target copy - original, mean [+-][\d.]+ \(SE ([\d.]+)\)"
        )[0],
        "ctl_n": int(official_no_line[0]),
        "ctl_mean": official_no_line[1],
        "ctl_se": official_no_line[2],
        "source": "sources/records_line_heldout_copies_official.{txt,json}",
    },
]
close(rows4[2]["run_mean"], 2.6062, 5e-5, "copies of the control in the later runs")
with open(os.path.join(DATA, "fig4_records_line_tests.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows4[0].keys()))
    w.writeheader()
    w.writerows(rows4)

# ---------------- predictions (figure 5 and the ledger's second and third tables)
value_blocks_screen = js(os.path.join(SRC, "value_blocks_screen.json"))["registered"]
kit_records_copies = js(os.path.join(SRC, "kit_records_on_copies.json"))
kit_mechanism = js(os.path.join(SRC, "kit_records_revision_mechanism.json"))
opening_values = js(os.path.join(SRC, "opening_values_on_copies.json"))
assert (
    kit_official["reading"]["prediction_1"] == "no gain shows"
    and kit_official["reading"]["prediction_2"] is False
    and kit_official["reading"]["prediction_3"] is True
)
assert (
    opening_values["predictions"]["prediction_1"] is False
    and opening_values["predictions"]["prediction_2"] is True
    and opening_values["predictions"]["prediction_3"] is True
)
assert [kit_mechanism[k]["holds"] for k in (f"prediction_{i}" for i in range(1, 9))] == [
    True,
    True,
    False,
    True,
    True,
    False,
    False,
    True,
]
assert kit_screen["rule"]["met"] is False
close(value_blocks_screen["hidden"]["mean"], -0.2083, 5e-5, "value-blocks screen, hidden target")
close(value_blocks_screen["score"]["mean"], -1.8250, 5e-5, "value-blocks screen, run score")
close(kit_records_copies["run_score_change"], 0.4927, 5e-5, "kit records on copies, run score")
close(kit_records_copies["rubric_item_6_3_level_change"], 0.049, 5e-4, "kit records on copies, rubric item 6.3")
close(dev_copies["hidden_target_change_mean"], -0.1042, 5e-5, "development copies, hidden target")


def f(x, d=4):
    return f"{x:+.{d}f}".replace("-", "−")


P = []  # the outcome of each registered prediction as the readouts give it, and its status, in table order


def add(outcome, status):
    assert status in ("held", "not held", "not read"), status
    P.append({"outcome": outcome, "status": status})


# Rubric item "frozen search for prior art" (6 points of a finding's score). The development judge and the three
# Claude judges scored without a working search, so the item got points only from the search frozen with a card, that
# is only for findings matched to a card; the official judge, and the development judge when it scored again with a
# working search, gave it to nearly every finding (novelty_item_*). offline_item_runs_* read the comparisons of run
# scores as given and without the item. The registered readings are those as given; each one cited from a judge
# without the search is given here with its reading without the item, and the outcome must not depend on it.
NOVELTY = {
    name: js(os.path.join(SRC, f"novelty_item_{name}.json"))
    for name in (
        "official",
        "development_judge_with_search",
        "development_judge",
        "sonnet",
        "sonnet_equal_budget",
        "opus",
        "haiku",
    )
}
for name, d in NOVELTY.items():
    matched, unmatched = d["item_by_match"]["matched"], d["item_by_match"]["unmatched"]
    if name in ("official", "development_judge_with_search"):
        assert unmatched["with_points_on_the_item"] >= 0.95 * unmatched["findings"], name
    else:
        assert unmatched["with_points_on_the_item"] == 0, name
        assert matched["with_points_on_the_item"] > 0.85 * matched["findings"], name
ITEM_RUNS = {
    name: js(os.path.join(SRC, f"offline_item_runs_{name}.json"))
    for name in ("official", "development_judge", "sonnet", "opus", "haiku", "sonnet_equal_budget")
}
close(
    ITEM_RUNS["official"]["as_given"]["a_minus_b"],
    REGISTERED_DIFF["protocol_two_seeds_minus_baseline"][0],
    5e-3,
    "run score, protocol - baseline, official",
)
for name, constant in (("haiku", 15.47), ("sonnet", 19.74), ("opus", 24.91), ("development_judge", 16.81)):
    close(ITEM_RUNS[name]["as_given"]["a_minus_b"], constant, 5e-3, "run score, protocol - baseline, " + name)
seven_runs = js(os.path.join(SRC, "equal_budget_seven_runs.json"))["readings"]["missing_as_0"]
for key, value in (
    ("a", seven_runs["protocol_one_run"]["mean"]),
    ("b", seven_runs["baseline_best_of_k"]["7"]["mean"]),
    ("a_minus_b", seven_runs["difference_by_k"]["7"]["mean"]),
):
    close(ITEM_RUNS["sonnet_equal_budget"]["as_given"][key], value, 1e-9, "equal budget, " + key)


def without_item(name):
    d = ITEM_RUNS[name]["without_the_item"]
    assert d["interval"][0] > 0  # each registered run-score difference cited here holds without the item as well
    return "without the prior-art item, which this judge gave only to findings matched to a card, {} [{}, {}]".format(
        f(d["a_minus_b"], 2), f(d["interval"][0], 2), f(d["interval"][1], 2)
    )


add(
    "+15.47 [+11.71, +19.19] on 29 tasks; 18 of 96 runs unscored (18.8%), above the registered limit of 10%; "
    + without_item("haiku"),
    "held",
)
add(
    "0.707 (78 scored runs)",
    "held",
)
add(
    "+0.04 [−0.78, +0.91]",
    "held",
)
add(
    "+19.74 [+16.81, +22.79] on 32 tasks; " + without_item("sonnet"),
    "held",
)
add(
    "0.810",
    "held",
)
add(
    "−0.82 [−1.56, −0.08]; the interval lies below 0",
    "not held",
)
add(
    "+1.06, 90% interval [−0.86, +3.06]; equivalence test (two one-sided tests) p = 0.010",
    "held",
)
add(
    "plain-values revision 84.6% of findings with the block, 60.6% of those within 800 characters; main-phenomena "
    "revision 85.0% and 91.2%",
    "not held",
)
add(
    "+3 (8 full cards against 5); cards at 'none' 0 against 2; against a control run of the protocol in the same "
    "setup: −1",
    "held",
)
add(
    "8/8 runs; −1.000 (on the boundary)",
    "held",
)
add(
    "a dropped number left uncorrected in 0/8 and 1/8 runs; the check asked in 7/8 and 6/8 runs; 23.8% and 30.8% of "
    "the numbers were moved into findings (plain-values revision first)",
    "not held",
)
add(
    "hidden target +1.5625 (plain-values) and +3.125 (main-phenomena); run score +1.125; penalty rise 0; block "
    "numbers all found in 6/8 and 5/8 runs (plain-values against the control run in the same setup: hidden target "
    "0.0000)",
    "not held",
)
add(
    "hidden target +0.7812, run score +0.3375, penalty 0",
    "not held",
)
add(
    "hidden target +2.3438, run score −2.3250, penalty 0",
    "not held",
)
add(
    "+19.99 [+17.42, +22.57]",
    "held",
)
add(
    "+18.53 [+16.29, +20.68]",
    "held",
)
add(
    "+1.22",
    "held",
)
add(
    "level 0 on 2 of the 5 cards",
    "not held",
)
add(
    "level 0.5 on 2 of the 5 cards; the diagnosis was recorded as 'uncertain'",
    "not held",
)
add(
    "114/120 = 95.0%",
    "held",
)
add(
    "20 of 24 runs",
    "not held",
)
add(
    "2.2500 − 1.8333 = +0.4167",
    "held",
)
add(
    "0 runs",
    "held",
)
add(
    "not read: no official scores were made",
    "not read",
)
add(
    "not read: no official scores were made",
    "not read",
)
add(
    f(value_blocks_screen["hidden"]["mean"]) + " (SE {:.4f})".format(value_blocks_screen["hidden"]["se"]),
    "not held",
)
add(
    f(value_blocks_screen["score"]["mean"]) + " (SE {:.4f})".format(value_blocks_screen["score"]["se"]),
    "held",
)
add(
    "0",
    "held",
)
add(
    "48/48 runs scored; the fallback rule was not triggered",
    "held",
)
add(
    "not read: the revision was not run",
    "not read",
)
add(
    "not read: the revision was not run",
    "not read",
)
add(
    f(dev_copies["run_score_change_mean"]) + " (SE {:.4f}; 31 up, 17 down)".format(dev_copies["run_score_change_se"]),
    "held",
)
add(
    "{:d} (originals 10)".format(dev_copies["full_separated_validation_count"]),
    "held",
)
add(
    f(dev_copies["hidden_target_change_mean"]) + " (SE 0.1333); 1 copy penalised",
    "not held",
)
add(
    f(dev_copies["no_line_run_score_change_mean"]) + " (SE 0.7901)",
    "held",
)
add(
    "7 by the registered parse (a recount after the readout, from the conversion tool's records: 1, in a run that "
    "got no line)",
    "not held",
)
add(
    f(heldout_copies_sonnet["run_score_change_mean"])
    + " (SE {:.4f}; 47 up, 17 down)".format(heldout_copies_sonnet["run_score_change_se"]),
    "held",
)
add(
    f(heldout_copies_sonnet["no_line_run_score_change_mean"]) + " (SE 1.5224)",
    "held",
)
add(
    f(heldout_copies_sonnet["hidden_target_change_mean"]) + " (SE 0.1670)",
    "held",
)
add(
    f(official_no_line[1]) + f" (SE {official_no_line[2]:.4f})",
    "held",
)
add(
    f(official_run[0]) + f" (SE {official_run[1]:.4f}; 50 up, 12 down)",
    "held",
)
add(
    f(heldout_copies_official["hidden_target_change_mean"]) + " (SE {:.4f})".format(rows4[3]["hidden_se"]),
    "held",
)
add(
    f(kit_records_copies["judge_drift"]) + " (SE 0.6839)",
    "held",
)
add(
    f(kit_records_copies["run_score_change"])
    + " (SE {:.4f}; 24 up, 23 down)".format(kit_records_copies["run_score_change_se"]),
    "not held",
)
add(
    f(kit_records_copies["hidden_target_change"]),
    "held",
)
add(
    "B {:.1f}, A {:.1f}".format(*tuple(kit_records_copies["full_separated_validation_with_and_without_kit_records"])),
    "held",
)
add(
    f(kit_records_copies["rubric_item_2_5_level_change"], 3),
    "held",
)
add(
    f(kit_records_copies["rubric_item_6_3_level_change"], 3),
    "not held",
)
add(
    "{} / {}".format(
        f(kit_records_copies["rubric_items_1_7_and_1_8_level_change"][0], 3),
        f(kit_records_copies["rubric_items_1_7_and_1_8_level_change"][1], 3),
    ),
    "held",
)
add(
    "7 of 7 (100%)",
    "held",
)
add(
    "40 of 40; 0 wrong citations",
    "held",
)
add(
    "13 of 19 (68.4%)",
    "not held",
)
add(
    "8 of 8",
    "held",
)
add(
    "+3.50 (first judge pass; 7 tasks up, 1 down)",
    "held",
)
add(
    "1 contradicting plan (of 90 verified on row files); 0 penalty receipts",
    "not held",
)
add(
    "(a) to (d) all pass; (e) in 4 of 8 runs",
    "not held",
)
add(
    "40/40; 39/39",
    "held",
)
add(
    "run {} (SE 1.5146), hidden {} (SE 0.3917); the predictions on recompute plans and on record form did not "
    "hold".format(f(kit_screen["rule"]["D_run"]), f(kit_screen["rule"]["D_hidden"])),
    "not held",
)
add(
    "not read: the planned second seed per system was not run",
    "not read",
)
add(
    "−0.3125 (SE 0.2046; 0 tasks up, 2 down)",
    "not held",
)
add(
    "−0.0187 (SE 0.6344)",
    "held",
)
add(
    "0 copies",
    "held",
)
add(
    "−1.25 (SE 1.55): 'no gain shows'",
    "not held",
)
add(
    "object 75% against 92%, scope 67% against 92%, direction 75% against 92%",
    "not held",
)
add(
    "+1.58 (SE 1.94)",
    "held",
)
# the coverage revision: record side from coverage_revision_records.json, score side from coverage_revision_scores.json
coverage_records = js(os.path.join(SRC, "coverage_revision_records.json"))["totals"]["s0"]
coverage_scores = js(os.path.join(SRC, "coverage_revision_scores.json"))
assert (
    coverage_records["runs"] == 8
    and coverage_records["early_yes"] == 8
    and (coverage_records["named"], coverage_records["own"], coverage_records["line"], coverage_records["none"])
    == (36, 33, 2, 1)
)
assert coverage_records["separated"] == 13 and coverage_records["findings"] == 40
assert coverage_scores["predictions"] == dict(
    coverage_scores["predictions"], read=True, prediction_3=True, prediction_4=False
)
close(coverage_scores["differences"]["run"]["mean"], 2.7250, 5e-5, "coverage revision, run score")
close(coverage_scores["differences"]["run"]["se"], 2.2010, 5e-5, "coverage revision, run score SE")
close(coverage_scores["predictions"]["object_gap"], 9.375, 5e-4, "coverage revision, object gap")
assert all(x <= 1e-9 for x in coverage_scores["differences"]["penalty"]["by_task"])
with open(os.path.join(SRC, "coverage_revision_mechanism.txt"), encoding="utf-8") as fm:
    assert (
        "prediction 4: runs completed with output validation passed and penalty 0: 8 of 8 (need 8) -> HOLDS" in fm.read()
    )
add(
    "{:d} of 8 runs; {:d} of {:d} named items within the slots (97.1%); "
    "of all {:d} named items: {:d} own finding, {:d} a line only (slots used up), {:d} none".format(
        coverage_records["early_yes"],
        coverage_records["own"],
        coverage_records["own"] + coverage_records["none"],
        coverage_records["named"],
        coverage_records["own"],
        coverage_records["line"],
        coverage_records["none"],
    ),
    "held",
)
add(
    "{:.2f} ({:d} in 8 runs)".format(coverage_records["separated"] / 8.0, coverage_records["separated"]),
    "held",
)
add(
    "{} (SE {:.4f}; 4 up, 4 down); penalty 0 in both systems; 8 of 8 completed and validated".format(
        f(coverage_scores["differences"]["run"]["mean"]), coverage_scores["differences"]["run"]["se"]
    ),
    "held",
)
add(
    "{:.1f}% (30 of 32) vs {:.1f}% (27 of 32): +{:.1f} points".format(
        coverage_scores["dims"]["coverage_revision"]["object_match"],
        coverage_scores["dims"]["kit_records_revision"]["object_match"],
        coverage_scores["predictions"]["object_gap"],
    ),
    "not held",
)
# the first build of the final system in real runs on development tasks; the held-out confirmation
# not run
first_build_records = js(os.path.join(SRC, "first_build_development_records.json"))
first_build_totals = first_build_records["totals"]
assert (
    first_build_records["arm"] == "first_build"
    and first_build_records["seed"] == "s0"
    and first_build_records["predictions"] == {"read": True, "prediction_1": True, "prediction_2": True}
)
assert (
    first_build_totals["runs_read"],
    first_build_totals["identical"],
    first_build_totals["kit_copy_equal"],
    first_build_totals["completed"],
) == (5, 5, 5, 5)
assert (
    first_build_totals["sections"],
    first_build_totals["expected"],
    first_build_totals["present"],
    first_build_totals["expected_citing_kit"],
    first_build_totals["runs_with_a_line"],
) == (
    23,
    13,
    13,
    9,
    4,
)
assert first_build_records == js(
    os.path.join(SRC, "first_build_development_records_preview.json")
)  # a second run of the same readout on a copy of the runs
add(
    "{:d} of {:d} runs unchanged; kit copy equal in {:d} of {:d}; "
    "{:d} lines expected, {:d} present ({:d} citing the kit code); {:d} runs with a line".format(
        first_build_totals["identical"],
        first_build_totals["runs_read"],
        first_build_totals["kit_copy_equal"],
        first_build_totals["runs_read"],
        first_build_totals["expected"],
        first_build_totals["present"],
        first_build_totals["expected_citing_kit"],
        first_build_totals["runs_with_a_line"],
    ),
    "held",
)
add(
    "{:d} of {:d}".format(first_build_totals["completed"], first_build_totals["runs_read"]),
    "held",
)
# the records line that also cites the validation result, on copies of two real development runs
validation_result_line = js(os.path.join(SRC, "records_line_with_validation_result.json"))
assert validation_result_line["predictions"] == {
    "read": True,
    "prediction_1": True,
    "prediction_2": True,
    "prediction_3": True,
    "prediction_4": True,
}
assert (
    validation_result_line["shown_and_credited"],
    validation_result_line["judgments_total"],
    validation_result_line["placebo_credited"],
    validation_result_line["placebo_judgments_total"],
) == (6, 6, 6, 6)
close(validation_result_line["changed_minus_original"]["run"], 8.25, 5e-3, "validation-result line, changed copy")
close(validation_result_line["placebo_minus_original"]["run"], -3.80, 5e-3, "validation-result line, placebo copy")
assert validation_result_line["changed_minus_original"]["penalty"] == 0
add(
    "{:d} of {:d} (original: 0 of 6)".format(
        validation_result_line["shown_and_credited"], validation_result_line["judgments_total"]
    ),
    "held",
)
add(
    f(validation_result_line["changed_minus_original"]["run"], 2) + " (one run)",
    "held",
)
add(
    "identical; {}; {:d} of {:d}".format(
        f(validation_result_line["placebo_minus_original"]["run"], 2),
        validation_result_line["placebo_credited"],
        validation_result_line["placebo_judgments_total"],
    ),
    "held",
)
add(
    "0, 0",
    "held",
)
# the final system (its kit writes the line that also cites the validation result), first real runs
final_dev_records = js(os.path.join(SRC, "final_system_development_records.json"))
final_dev_totals = final_dev_records["totals"]
assert (
    final_dev_records["arm"] == "final"
    and final_dev_records["seed"] == "s0"
    and final_dev_records["predictions"] == {"read": True, "reports_carry_tool_lines": True, "runs_completed": True}
)
assert (
    final_dev_totals["runs_read"],
    final_dev_totals["identical"],
    final_dev_totals["kit_copy_equal"],
    final_dev_totals["completed"],
) == (5, 5, 5, 5)
assert (
    final_dev_totals["sections"],
    final_dev_totals["expected"],
    final_dev_totals["present"],
    final_dev_totals["expected_citing_kit"],
    final_dev_totals["runs_with_a_line"],
) == (
    25,
    16,
    16,
    9,
    4,
)
final_dev_scores = js(os.path.join(SRC, "final_system_development_scores.json"))
assert final_dev_scores["warning"] == {
    "read": True,
    "warning": False,
    "run": final_dev_scores["differences"]["run"]["mean"],
    "penalty_only_new": 0,
}
close(final_dev_scores["differences"]["run"]["mean"], 5.46, 5e-3, "final dev run difference")
close(final_dev_scores["differences"]["hidden"]["mean"], 0.50, 5e-3, "final dev hidden difference")
add(
    "{:d} of {:d} runs unchanged; kit copy equal in {:d} of {:d}; "
    "{:d} lines expected, {:d} present ({:d} citing the kit code); {:d} runs with a line".format(
        final_dev_totals["identical"],
        final_dev_totals["runs_read"],
        final_dev_totals["kit_copy_equal"],
        final_dev_totals["runs_read"],
        final_dev_totals["expected"],
        final_dev_totals["present"],
        final_dev_totals["expected_citing_kit"],
        final_dev_totals["runs_with_a_line"],
    ),
    "held",
)
add(
    "{:d} of {:d}".format(final_dev_totals["completed"], final_dev_totals["runs_read"]),
    "held",
)
# the held-out confirmation, read by the registered readouts; the count of lines citing a validation result is
# descriptive
confirmation = js(os.path.join(SRC, "confirmation_scores.json"))
records_final = js(os.path.join(SRC, "confirmation_records_final.json"))
records_protocol = js(os.path.join(SRC, "confirmation_records_protocol.json"))
guard_final = js(os.path.join(SRC, "confirmation_guard_final.json"))
guard_protocol = js(os.path.join(SRC, "confirmation_guard_protocol.json"))
citations = js(os.path.join(SRC, "validation_result_citations_final_heldout.json"))
without_flagged = js(os.path.join(SRC, "confirmation_scores_without_flagged_tasks.json"))
assert confirmation["read"] is True and confirmation["n_tasks"] == 32 and confirmation["seed"] == "s7"
assert (
    records_final["arm"] == "final"
    and records_protocol["arm"] == "protocol"
    and guard_final["arm"] == "final"
    and guard_protocol["arm"] == "protocol"
)
assert records_final["seed"] == records_protocol["seed"] == guard_final["seed"] == guard_protocol["seed"] == "s7"
HN = {True: "held", False: "not held", None: "not read"}
paired, completed, totals_final = confirmation["paired"], confirmation["counts"], records_final["totals"]


def ci(d, dec=2):
    return "{} [{}, {}]".format(f(d["mean"], dec), f(d["lo"], dec), f(d["hi"], dec))


add(
    "{} (SE {:.2f}; {:d} up, {:d} down; {:d} pairs)".format(
        ci(paired["score"]),
        paired["score"]["se"],
        paired["score"]["up"],
        paired["score"]["down"],
        confirmation["runs_completed"]["pairs"],
    ),
    HN[confirmation["run_score_gain"]["holds"]],
)
add(
    ci(paired["hidden"]),
    HN[confirmation["hidden_target_change"]["holds"]],
)
add(
    "identical in {:d} of {:d} completed runs; kit copy equal in {:d} of {:d}; "
    "{:d} lines expected, {:d} present ({:d} citing the kit code, {:d} also citing a validation result); {:d} runs "
    "with a line".format(
        totals_final["identical"],
        totals_final["completed"],
        totals_final["kit_copy_equal"],
        totals_final["completed"],
        totals_final["expected"],
        totals_final["present"],
        totals_final["expected_citing_kit"],
        citations["totals"]["citing_kit_code_and_validation_result"],
        totals_final["runs_with_a_line"],
    ),
    HN[records_final["reports_carry_tool_lines"]],
)
add(
    "completed: final {:d} of 32, protocol {:d} of 32; {:d} pairs, {:d} dropped".format(
        completed["final"]["completed"],
        completed["protocol"]["completed"],
        confirmation["runs_completed"]["pairs"],
        confirmation["runs_completed"]["dropped"],
    ),
    HN[confirmation["runs_completed"]["holds"]],
)
add(
    "{} (paper mean on the paired tasks {:.2f})".format(
        ci(confirmation["final_minus_paper_best"]), confirmation["final_minus_paper_best"]["paper_mean"]
    ),
    HN[confirmation["final_minus_paper_best"]["holds"]],
)
# ---------------- choosing among runs: a model chooses five of the findings of four runs (development judge)
chooser = js(os.path.join(SRC, "model_selectors_development_judge.json"))
assert chooser["calls"] == 124 and chooser["call_errors"] == 0
assert set(chooser["tasks_without_usable_answer"].values()) == {0}


def iv(d, dec=2):
    return "{} [{}, {}]".format(f(d["mean"], dec), f(d["interval"][0], dec), f(d["interval"][1], dec))


half_oracle = chooser["minus_single"]["oracle"]["mean"] / 2
close(half_oracle, 1.04, 5e-3, "model chooser, half the oracle's gain")
# Two of these selectors read the judge's per-finding score, which under the development judge holds the prior-art
# item (see NOVELTY above): they read the cards. The readings without the item come from a second grouping with the
# same prompts at temperature 0.
# A prediction about such a selector holds only if it holds without the item.
without_item_dev = js(os.path.join(SRC, "evidence_selectors_development_judge_without_novelty.json"))
assert without_item_dev["judge_score"] == "without-novelty" and without_item_dev["tasks"] == chooser["tasks"]
AS_REGISTERED = "as registered, read with a judge score that holds an item given only to findings matched to a card"
d = chooser["minus_single"]["importance"]
add(
    "{} on {:d} tasks".format(iv(d), chooser["tasks"]),
    HN[d["mean"] >= round(half_oracle, 2) and d["interval"][0] > 0],
)
d, e = chooser["minus_single"]["consensus"], without_item_dev["minus_single"]["consensus"]
add(
    "{} on {:d} tasks {}; without that item {} (second grouping pass)".format(
        iv(d), chooser["tasks"], AS_REGISTERED, iv(e)
    ),
    HN[e["mean"] >= round(half_oracle, 2) and e["interval"][0] > 0],
)
for name in ("importance", "consensus"):
    d, e = chooser["minus_judge"][name], without_item_dev["minus_judge"][name]
    add(
        f"{iv(d)} {AS_REGISTERED}; without that item {iv(e)} (second pass)",
        HN[e["interval"][0] > 0],
    )
    assert (d["interval"][0] > 0) is (e["interval"][0] > 0)  # the same status with the item
# ---------------- choosing among runs: what several runs reach together (Sonnet and the official judge)
pooled_sonnet = js(os.path.join(SRC, "pooled_runs_sonnet_baseline.json"))
rescoring = js(os.path.join(SRC, "pooled_runs_sonnet_rescoring.json"))
pooled_official = js(os.path.join(SRC, "pooled_runs_official_protocol.json"))
assert pooled_sonnet["tasks"] == 29 and pooled_official["tasks"] == 32 and rescoring["tasks"] == 32
gain_2 = pooled_sonnet["differences_from_single"]["pooled_k2"]
add(
    "{} on {:d} tasks".format(iv(gain_2), pooled_sonnet["tasks"]),
    HN[gain_2["mean"] >= 0.6 and gain_2["interval"][0] > 0],
)
gain_8 = pooled_sonnet["differences_from_single"]["pooled_k8"]
add(iv(gain_8), HN[gain_8["mean"] >= 1.5 and gain_8["interval"][0] > 1.0])
pooled_sonnet_without = js(os.path.join(SRC, "pooled_runs_sonnet_baseline_without_novelty.json"))
assert pooled_sonnet_without["judge_score"] == "without-novelty"
for key in ("pooled_k2", "pooled_k8", "run_oracle", "find_random", "find_all"):  # these read no judge score
    assert pooled_sonnet_without["differences_from_single"][key] == pooled_sonnet["differences_from_single"][key], key


def holds_by_quality(pool):
    d, s = pool["differences_from_single"]["run_quality"], pool["share_of_oracle_gain"]["run_quality"]
    return d["interval"][0] <= 0 <= d["interval"][1] or s < 0.3


by_quality = pooled_sonnet["differences_from_single"]["run_quality"]
share = pooled_sonnet["share_of_oracle_gain"]["run_quality"]
by_quality_without = pooled_sonnet_without["differences_from_single"]["run_quality"]
assert holds_by_quality(pooled_sonnet) is holds_by_quality(pooled_sonnet_without)
add(
    "{}; {:.2f} of the gain of the run chosen with hindsight; without the prior-art item, which Sonnet gave only to "
    "findings matched to a card, {}; {:.2f}".format(
        iv(by_quality), share, iv(by_quality_without), pooled_sonnet_without["share_of_oracle_gain"]["run_quality"]
    ),
    HN[holds_by_quality(pooled_sonnet)],
)
noise = rescoring["noise_only_pooled_gain_two_scorings"]
add(
    "{}; {:d} of {:d} card judgments changed level".format(
        iv(noise), rescoring["judgments_that_changed_level"], rescoring["card_judgments"]
    ),
    HN[noise["mean"] <= gain_2["mean"] / 2],
)
gain_official = pooled_official["differences_from_single"]["pooled_k2"]
add(
    "{} on {:d} tasks".format(iv(gain_official), pooled_official["tasks"]),
    HN[gain_official["mean"] >= 0.5 and gain_official["interval"][0] > 0],
)
# ---------------- choosing among runs: domain evidence from before the task as a selector
evidence_dev = js(os.path.join(SRC, "evidence_selectors_development_judge.json"))
evidence_official = js(os.path.join(SRC, "evidence_selectors_official.json"))
for pool, tasks in ((evidence_dev, 31), (evidence_official, 32)):
    assert pool["tasks"] == tasks and pool["call_errors"] == 0
    assert set(pool["tasks_without_usable_answer"].values()) == {0}
close(evidence_dev["readings"]["consensus"]["mean"], chooser["readings"]["consensus"]["mean"], 1e-9, "consensus again")
# Without the prior-art item only the readings that use the judge's per-finding score move (development judge);
# under the official judge every finding carries the item and nothing moves.
evidence_official_without = js(os.path.join(SRC, "evidence_selectors_official_without_novelty.json"))
assert {k: v for k, v in evidence_official_without.items() if k != "judge_score"} == evidence_official
for name in ("single", "random", "importance", "evidence", "consensus_evidence", "evidence_distinct", "oracle"):
    assert without_item_dev["readings"][name] == evidence_dev["readings"][name], name
assert without_item_dev["evidence_minus_importance"] == evidence_dev["evidence_minus_importance"]
curve = js(os.path.join(SRC, "consensus_curve_development_judge.json"))
curve_without = js(os.path.join(SRC, "consensus_curve_development_judge_without_novelty.json"))
assert curve_without["judge_score"] == "without-novelty" and curve["replication"] == curve_without["replication"]
close(curve["controls"]["consensus"]["mean"], evidence_dev["readings"]["consensus"]["mean"], 1e-9, "curve, as given")
close(curve_without["controls"]["consensus"]["mean"], without_item_dev["readings"]["consensus"]["mean"], 1e-9, "curve")
d = evidence_dev["evidence_minus_importance"]
add("{} on {:d} tasks".format(iv(d), evidence_dev["tasks"]), HN[d["mean"] >= 0.5 and d["interval"][0] > 0])
d = evidence_dev["minus_single"]["consensus_evidence"]
add(iv(d), HN[d["mean"] >= 0.75 and d["interval"][0] > 0])
d = evidence_dev["minus_single"]["evidence"]
add(iv(d), HN[d["interval"][0] > 0])
d = evidence_official["minus_single"]["consensus_evidence"]
add("{} on {:d} tasks".format(iv(d), evidence_official["tasks"]), HN[d["mean"] >= 0.5 and d["interval"][0] > 0])
d = evidence_official["evidence_minus_importance"]
add(iv(d), HN[d["mean"] >= 0.5 and d["interval"][0] > 0])
PART_LABEL = {
    "score": "run score",
    "quality": "quality (0-80)",
    "hidden": "hidden target (0-10)",
    "yield": "yield (0-10)",
    "penalty": "penalty (0-10)",
}
g_clean = guard_final["clean"] is True and guard_protocol["clean"] is True
pp_calls = without_flagged["arms"]["final"]["pythonpath"] + without_flagged["arms"]["protocol"]["pythonpath"]
pp_runs = without_flagged["arms"]["final"]["runs_flagged"] + without_flagged["arms"]["protocol"]["runs_flagged"]
assert (
    sum(
        without_flagged["arms"][k][j]
        for k in ("final", "protocol")
        for j in ("foreign", "env_stops", "pp_own_kit", "pp_other_kit")
    )
    == 0
)
assert without_flagged["pairs_all"] == 32 and without_flagged["pairs_left"] == 32 - without_flagged["tasks_concerned"]
close(without_flagged["all tasks"]["score"]["mean"], paired["score"]["mean"], 1e-9, "excl readout, all tasks")
fig6 = {
    "about": (
        "Held-out confirmation of the final system in real runs: official judge, 32 held-out tasks, one new seed "
        "per system; the control is the protocol and the final system is the protocol whose kit writes the records "
        "line. Means over tasks and paired differences (final system - control) with 95% bootstrap intervals over "
        "tasks, as printed by the registered readout code/readouts/confirmation_scores.py. Aggregates only."
    ),
    "pairs": confirmation["runs_completed"]["pairs"],
    "arms": [
        {
            "key": "control",
            "label": "Protocol",
            "runs": completed["protocol"]["completed_and_scored"],
            **confirmation["arms"]["protocol"]["score"],
        },
        {
            "key": "final",
            "label": "Protocol + records line",
            "runs": completed["final"]["completed_and_scored"],
            **confirmation["arms"]["final"]["score"],
        },
    ],
    "paper_claude_code": confirmation["final_minus_paper_best"]["paper_mean"],
    "paired": [
        dict(key=k, label=PART_LABEL[k], **paired[k]) for k in ("score", "quality", "hidden", "yield", "penalty")
    ],
    "registered_predictions": {
        "run score: mean at least +2.5 and 95% lower bound above 0": confirmation["run_score_gain"]["holds"],
        "hidden target within +-1.5": confirmation["hidden_target_change"]["holds"],
        "every report carries exactly the tool's records lines": records_final["reports_carry_tool_lines"],
        "at least 31 of 32 runs completed per arm": confirmation["runs_completed"]["holds"],
        "final system - best system in the paper: 95% lower bound at least +15": confirmation["final_minus_paper_best"][
            "holds"
        ],
    },
    "final_system_minus_paper_best": {k: confirmation["final_minus_paper_best"][k] for k in ("mean", "lo", "hi")},
    "control_records_lines": records_protocol["totals"]["present"],
    "guard_clean_both_arms": g_clean,
    "guard": {
        "pythonpath_calls": pp_calls,
        "runs_flagged": pp_runs,
        "tasks_concerned": without_flagged["tasks_concerned"],
        "calls_naming_another_kit": 0,
        "environment_stops": 0,
        "without_the_tasks_concerned": without_flagged["without the tasks concerned"],
    },
}
with open(os.path.join(DATA, "fig6_heldout_confirmation.json"), "w", encoding="utf-8", newline="\n") as fo:
    json.dump(fig6, fo, indent=1)
# ----------------------------------------------------- the protocol and the baseline at the paper's context limits
# One run per held-out task and system at OpenScience's default limits for a locally served model (32,768 tokens of
# context and 8,192 of output), official judge: its six registered predictions join the record, read from
# sources/scores_at_the_paper_settings.json when it exists. A reading is printed at two decimals, or with as many more
# as keep each of its numbers on the side of the bound that the full value is on.
PAPER_SETTINGS = os.path.join(SRC, "scores_at_the_paper_settings.json")
PAPER_SETTINGS_SIDE = {
    2: lambda m, lo, hi: lo > 0,
    3: lambda m, lo, hi: m >= 10.0 - 1e-9,
    4: lambda m, lo, hi: lo > 0,
    5: lambda m, lo, hi: lo >= -4.0 - 1e-9 and hi <= 4.0 + 1e-9,
    6: lambda m, lo, hi: abs(m) <= 1.5 + 1e-9,
}


def paper_settings_reading(p):
    """A registered prediction's reading at the paper's settings: its mean, signed, with its interval but for item 3."""
    values = (p["mean"], p.get("lower_end_90", p.get("lower_end")), p.get("upper_end_90", p.get("upper_end")))
    side = PAPER_SETTINGS_SIDE[p["item"]]
    full = side(*values)
    digits = next(d for d in range(2, 13) if side(*(None if v is None else float(f"{v:.{d}f}") for v in values)) == full)

    def shown(v):
        s = f"{v:+.{digits}f}"
        return f"{0:.{digits}f}" if float(s) == 0 else s.replace("-", "−")

    if p["item"] == 3:
        return shown(values[0])
    return f"{shown(values[0])} [{shown(values[1])}, {shown(values[2])}]"


if os.path.isfile(PAPER_SETTINGS):
    paper_settings = js(PAPER_SETTINGS)
    done = paper_settings["runs_completed"]
    n_tasks = paper_settings["tasks"]
    add(
        f"completed: protocol {done['protocol']} of {n_tasks}, baseline {done['baseline']} of {n_tasks}; "
        f"{paper_settings['pairs']} pairs, {paper_settings['tasks_without_a_pair']} tasks without a pair",
        paper_settings["predictions"][0]["status"],
    )
    for p in paper_settings["predictions"][1:]:
        read = p["status"] != "not read"
        add(paper_settings_reading(p) if read else "not read: more than 2 tasks have no pair", p["status"])
# The rows of P are built from the readouts and carry the as-run names of the systems and the tests.
# prediction_text.json states the same rows in plain words, in the same order. A row's plain wording must have the
# row's status and every number of its threshold and its outcome; then the plain rows are written, by group.
GROUPS = (
    "Scoring pipeline and further judges",
    "The protocol against the baseline",
    "The records line on finished runs",
    "The final system in real runs",
    "Later revisions of the protocol",
    "Diagnosis of the hidden target",
    "Choosing among runs",
)
NUMBER = re.compile(r"\d+\.\d+|\d+ of \d+|\d+%")
PLAIN_ROWS = js(os.path.join(HERE, "prediction_text.json"))
assert len(PLAIN_ROWS) == len(P), (len(PLAIN_ROWS), len(P))
for row, plain in zip(P, PLAIN_ROWS, strict=True):
    assert plain["status"] == row["status"], plain["prediction"]
    assert plain["group"] in GROUPS, plain["group"]
    missing = set(NUMBER.findall(row["outcome"])) - set(NUMBER.findall(plain["outcome"]))
    assert not missing, (plain["prediction"], sorted(missing))
    if plain["source"] == FROM_THE_LOG:  # a value of the log, which has no readout file here
        continue
    for path in filter(None, (part.strip() for part in plain["source"].split(";"))):
        assert os.path.isfile(os.path.join(ROOT, path)), path
FIELDS = ("group", "test", "prediction", "outcome", "status", "source")
with open(os.path.join(DATA, "predictions.csv"), "w", newline="", encoding="utf-8") as fo:
    w = csv.DictWriter(fo, fieldnames=FIELDS)
    w.writeheader()
    for group in GROUPS:
        w.writerows({k: plain[k] for k in FIELDS} for plain in PLAIN_ROWS if plain["group"] == group)
# ---------------------------------------------------------------- figure 9: choosing among runs
# Hidden target of five chosen findings (or of one chosen run) minus one run, paired by task. The oracle takes each
# card at its best level over all runs of the pool, so it uses the cards; so does counting every finding of the five
# shared groups, the last row of the development-judge panel. That panel reads the judge's per-finding score without
# the prior-art item (see NOVELTY above).


def row(label, d, kind):
    return {"label": label, "kind": kind, "mean": d["mean"], "lo": d["interval"][0], "hi": d["interval"][1]}


official_single = pooled_official["readings"]["single"]["mean"]
close(evidence_official["readings"]["single"]["mean"], official_single, 1e-9, "one run, official pool")
dev_single = evidence_dev["readings"]["single"]["mean"]
fig9 = {
    "about": (
        "Hidden target (0 to 10) of a choice among the runs of one task minus one run, paired by task, 95% bootstrap "
        "interval over held-out tasks. A selector chooses five findings; a card counts at the level of a run whose "
        "matched finding was chosen. Hollow rows use the cards: the oracle, and every finding of the shared groups. "
        "Under the development judge the judge's per-finding score is read without rubric item 'frozen search for "
        "prior art', which that judge gave only to findings matched to a card."
    ),
    "panels": [
        {
            "title": "Official judge",
            "pool": "three protocol runs per task, {:d} tasks".format(pooled_official["tasks"]),
            "one_run": official_single,
            "rows": [
                row(
                    "best of each card over the runs (oracle)",
                    pooled_official["differences_from_single"]["pooled_k3"],
                    "oracle",
                ),
                row(
                    "run with the best quality score", pooled_official["differences_from_single"]["run_quality"], "judge"
                ),
                row("five best-scored findings", pooled_official["differences_from_single"]["find_judge"], "judge"),
                row("five findings at random", pooled_official["differences_from_single"]["find_random"], "chance"),
                row("model: five most important", evidence_official["minus_single"]["importance"], "model"),
                row("model, with earlier literature", evidence_official["minus_single"]["evidence"], "model"),
                row(
                    "shared by most runs, judge picks the finding",
                    evidence_official["minus_single"]["consensus"],
                    "shared",
                ),
                row(
                    "shared by most runs, no judge score",
                    evidence_official["minus_single"]["consensus_evidence"],
                    "shared",
                ),
            ],
        },
        {
            "title": "Development judge, score without the prior-art item",
            "pool": "two protocol runs and two of the version before the released one per task, {:d} tasks".format(
                without_item_dev["tasks"]
            ),
            "one_run": dev_single,
            "rows": [
                row("best of each card over the runs (oracle)", without_item_dev["minus_single"]["oracle"], "oracle"),
                row("five best-scored findings", without_item_dev["minus_single"]["judge"], "judge"),
                row("five findings at random", without_item_dev["minus_single"]["random"], "chance"),
                row("model: five most important", without_item_dev["minus_single"]["importance"], "model"),
                row("model, with earlier literature", without_item_dev["minus_single"]["evidence"], "model"),
                row(
                    "shared by most runs, judge picks the finding",
                    without_item_dev["minus_single"]["consensus"],
                    "shared",
                ),
                row(
                    "shared by most runs, no judge score",
                    without_item_dev["minus_single"]["consensus_evidence"],
                    "shared",
                ),
                row(
                    "shared by most runs, every finding of the groups",
                    curve_without["controls_minus_single"]["consensus_whole_groups"],
                    "oracle",
                ),
            ],
        },
    ],
}
with open(os.path.join(DATA, "fig9_choosing_among_runs.json"), "w", encoding="utf-8", newline="\n") as fo:
    json.dump(fig9, fo, indent=1)
# ---------------------------------------------------------------- figure 7: what the score rewards
# The registered two-by-two test of the protocol and the review round and its two re-measurements. No readout file
# of these tests is in the repository: every value is a constant reported from the experiment's log.
fig7 = {
    "about": (
        "Registered two-by-two test of the earlier version of the protocol and of the review round: four systems, three "
        "seeds, 271 runs, development judge. Effects are means over tasks with 95% bootstrap intervals over tasks; "
        "the parts of the score overlap and are not a full breakdown. "
        "The values are reported from the experiment's log; no readout in this repository."
    ),
    "tib": [
        {"key": "total", "label": "TIB run score", "mean": 8.78, "lo": 6.98, "hi": 10.49},
        {"key": "code", "label": "items the scoring program checks by code", "mean": 8.27, "lo": 7.54, "hi": 9.04},
        {"key": "judge", "label": "items the judge scores", "mean": 3.21, "lo": 2.45, "hi": 3.95},
        {
            "key": "conclusion",
            "label": "of these: items on the conclusion itself",
            "mean": 0.37,
            "lo": -0.21,
            "hi": 0.95,
        },
        {"key": "hidden", "label": "hidden target", "mean": -1.45, "lo": -2.18, "hi": -0.69},
    ],
    "truth": [
        {
            "measurement": "first version",
            "tasks": 21,
            "protocol": [-0.015, -0.104, 0.067],
            "review": [0.074, -0.055, 0.205],
        },
        {
            "measurement": "second version",
            "tasks": 22,
            "protocol": [-0.006, -0.086, 0.067],
            "review": [0.077, -0.024, 0.178],
        },
        {
            "measurement": "third version",
            "tasks": 23,
            "protocol": [-0.010, -0.081, 0.058],
            "review": [0.005, -0.077, 0.085],
        },
    ],
    "registered_upper_bound": 0.15,
}
assert all(row["protocol"][2] < fig7["registered_upper_bound"] for row in fig7["truth"])  # the registered reading holds
assert all(row["review"][1] <= 0 for row in fig7["truth"])  # the review effect is confirmed under no measurement
with open(os.path.join(DATA, "fig7_score_and_truth.json"), "w", encoding="utf-8", newline="\n") as fo:
    json.dump(fig7, fo, indent=1)

# ---------------------------------------------------------------- the verifier across runs
# Every number of figure 10 and of the verifier's prediction table is copied from sources/verifier_*.json, which hold
# the result files of the verifier's registered tests under plain names (sources/README.md).
VERIFIER = {
    name: js(os.path.join(SRC, f"verifier_{name}.json"))
    for name in (
        "fresh_worlds",
        "agent_findings",
        "limits_from_key",
        "groupings_agent_findings",
        "limits_with_model_step",
        "between_batches_agent_runs",
        "benchmark_findings",
        "recompute",
        "predictions",
    )
}
agent = VERIFIER["agent_findings"]
with_model = VERIFIER["limits_with_model_step"]["settings"]
between_runs = VERIFIER["between_batches_agent_runs"]
benchmark = VERIFIER["benchmark_findings"]
assert agent["recomputation_exact"] is True and VERIFIER["groupings_agent_findings"]["recomputation"]["exact"] is True
assert sum(agent["verdicts"]["artifact"].values()) == agent["artifact_findings"]
assert sum(agent["verdicts"]["true"].values()) == agent["true_findings"]
assert sum(agent["status"].values()) == agent["findings"]
assert sum(between_runs["status"].values()) == between_runs["findings"]
assert sum(benchmark["coverage"]["all"]["status"].values()) == benchmark["findings"]
for pool in ("protocol_runs", "baseline_runs"):  # the recompute stopped at its validity checks: no contrast is read
    checks = VERIFIER["recompute"][pool]
    assert checks["interpretable"] is False and not checks["check_a"]["passed"] and not checks["check_c"]["passed"]


def refuted(label, d, cls, kind="data", kept=False):
    """A row of figure 10: the share of findings refuted with its 95% interval. kept=True turns a share of findings
    kept into the share refuted (one minus it, the interval turned the same way)."""
    m, lo, hi = d["estimate"], d["interval"][0], d["interval"][1]
    if kept:
        m, lo, hi = 1 - m, 1 - hi, 1 - lo
    return {"label": label, "class": cls, "kind": kind, "mean": round(m, 4), "lo": round(lo, 4), "hi": round(hi, 4)}


on_text = {name: with_model[name]["rule"]["from_text"] for name in with_model}
within_text = {name: with_model[name]["rule_or_within_level"]["from_text"] for name in with_model}
rule_8, within_8 = between_runs["refuted"]["rule"], between_runs["refuted"]["rule_or_within_level"]
n_between = between_runs["per_finding"]["between_batch_artifact"]["findings"]
assert rule_8["between_batch_artifact"]["findings"] == n_between
decided = benchmark["refuted"]["rule"]["all"]
fig10 = {
    "about": (
        "Share of findings refuted (0 to 1) with its 95% bootstrap interval, over worlds on planted worlds and "
        "over tasks on the benchmark. Colour: the finding's cause where the world's key gives it (an artifact planted "
        "inside batches, an artifact made between batches, a true effect); grey for all findings whatever their cause, "
        "and on the benchmark, where no truth is known. For true findings the share refuted is one minus the share "
        "kept. Hollow rows: the same check on a grouping that carries nothing (a random grouping with the batch sizes, "
        "or a random twin of each grouping column with the same level sizes on the same rows). Claims from the "
        "finding's text through the model step; a finding without an evaluated effect counts as not refuted, except "
        "in the benchmark's first two rows, which count only the findings the rule decides."
    ),
    "panels": [
        {
            "title": "Findings of agent runs on planted worlds",
            "subtitle": (
                f"{agent['worlds']} worlds, {agent['artifact_findings']} artifact and "
                f"{agent['true_findings']} true findings"
            ),
            "rows": [
                refuted("the rule", agent["rule"]["all_groupings"]["artifact_refuted"], "artifact"),
                refuted("the rule", agent["rule"]["all_groupings"]["true_kept"], "true", kept=True),
                refuted(
                    "the rule on a random grouping",
                    agent["rule"]["random_grouping"]["artifact_refuted"],
                    "artifact",
                    "random",
                ),
                refuted(
                    "the rule on a random grouping",
                    agent["rule"]["random_grouping"]["true_kept"],
                    "true",
                    "random",
                    kept=True,
                ),
                refuted(
                    "validation on a hold-out of random rows",
                    agent["rule"]["random_hold_out"]["artifact_refuted"],
                    "artifact",
                ),
                refuted(
                    "validation on a hold-out of random rows",
                    agent["rule"]["random_hold_out"]["true_kept"],
                    "true",
                    kept=True,
                ),
                refuted("agreement between runs", agent["rule"]["found_by_two_runs"]["artifact_refuted"], "artifact"),
                refuted("agreement between runs", agent["rule"]["found_by_two_runs"]["true_kept"], "true", kept=True),
                refuted(
                    "testing on new batches, which no run can do",
                    agent["rule"]["new_batches"]["artifact_refuted"],
                    "artifact",
                ),
                refuted(
                    "testing on new batches, which no run can do",
                    agent["rule"]["new_batches"]["true_kept"],
                    "true",
                    kept=True,
                ),
            ],
        },
        {
            "title": "Where the rule stops, with the model step",
            "subtitle": f"fresh planted worlds, {with_model['base']['worlds']} per setting",
            "rows": [
                refuted(
                    "seven grouping columns, rule over all",
                    on_text["seven_groupings"]["all_groupings"]["artifact_refuted"],
                    "artifact",
                ),
                refuted(
                    "seven grouping columns, rule over batch alone",
                    on_text["seven_groupings"]["batch_alone"]["artifact_refuted"],
                    "artifact",
                ),
                refuted(
                    "true effects of one size in every batch",
                    on_text["base"]["all_groupings"]["true_kept"],
                    "true",
                    kept=True,
                ),
                refuted(
                    "true effects that vary strongly between batches",
                    on_text["true_effects_vary_strongly"]["all_groupings"]["true_kept"],
                    "true",
                    kept=True,
                ),
                refuted(
                    "artifact between batches, the rule",
                    on_text["artifact_between_batches"]["all_groupings"]["between_batch_artifact_refuted"],
                    "between",
                ),
                refuted(
                    "artifact between batches, within-level test",
                    within_text["artifact_between_batches"]["all_groupings"]["between_batch_artifact_refuted"],
                    "between",
                ),
                refuted(
                    "the same on a random grouping",
                    within_text["artifact_between_batches"]["random_grouping"]["between_batch_artifact_refuted"],
                    "between",
                    "random",
                ),
            ],
        },
        {
            "title": "Agent runs on worlds with an artifact between batches",
            "subtitle": (
                f"{between_runs['worlds']} worlds, {between_runs['runs']} runs, {between_runs['findings']} "
                f"findings, {n_between} of them state the artifact between batches"
            ),
            "rows": [
                refuted(
                    f"artifact between batches ({n_between}), the rule",
                    rule_8["between_batch_artifact"]["batch_column"],
                    "between",
                ),
                refuted(
                    f"artifact between batches ({n_between}), within-level test",
                    within_8["between_batch_artifact"]["batch_column"],
                    "between",
                ),
                refuted(
                    f"artifact inside batches ({rule_8['artifact']['findings']}), the rule",
                    rule_8["artifact"]["batch_column"],
                    "artifact",
                ),
                refuted(
                    f"true effects ({rule_8['true']['findings']}), the rule", rule_8["true"]["batch_column"], "true"
                ),
                refuted(
                    "all findings on a random grouping, the rule", rule_8["all"]["random_grouping"], "all", "random"
                ),
                refuted(
                    "all findings on a random grouping, within-level test",
                    within_8["all"]["random_grouping"],
                    "all",
                    "random",
                ),
            ],
        },
        {
            "title": "The benchmark's own findings",
            "subtitle": f"{benchmark['tasks']} held-out tasks, {benchmark['findings']} findings, no truth label",
            "rows": [
                refuted("findings the rule decides, data's groupings", decided["data_groupings_among_decided"], "all"),
                refuted(
                    "findings the rule decides, random twins", decided["random_twins_among_decided"], "all", "random"
                ),
                refuted("all findings, data's groupings", decided["data_groupings"], "all"),
                refuted("all findings, random twins", decided["random_twins"], "all", "random"),
            ],
        },
    ],
}
with open(os.path.join(DATA, "fig10_verifier_across_runs.json"), "w", encoding="utf-8", newline="\n") as fo:
    json.dump(fig10, fo, indent=1)

# ---------------------------------------------------------------- the contrast rule (figure 11)
# Every number of figure 11 is copied from sources/verifier_contrast_rule_*.json. Two of its tests re-run stored
# effects of runs that were still being re-run when the other files were written (with_model_step, agent_findings): a
# test without its file has no prediction in sources/verifier_predictions.json either, and what is built from it is
# left out here.
CONTRAST_TESTS = ("from_key", "with_model_step", "between_batches_agent_runs", "agent_findings", "benchmark_findings")
CONTRAST = {}
for name in CONTRAST_TESTS:
    path = os.path.join(SRC, f"verifier_contrast_rule_{name}.json")
    if os.path.isfile(path):
        CONTRAST[name] = js(path)
    stated = any(p["test"] == "contrast_rule_" + name for p in VERIFIER["predictions"]["predictions"])
    assert stated is (name in CONTRAST), name
assert {"from_key", "between_batches_agent_runs", "benchmark_findings"} <= set(CONTRAST)
contrast_method = CONTRAST["from_key"]["method"]
assert (
    contrast_method["effect_on_all_rows_z_at_least"],
    contrast_method["level"],
    contrast_method["within_level_z_below"],
) == (1.96, 0.01, 1.96)
contrast_runs, contrast_bench = CONTRAST["between_batches_agent_runs"], CONTRAST["benchmark_findings"]
assert contrast_runs["recomputation"]["exact"] is True and contrast_bench["recomputation"]["exact"] is True
# a test whose stored values did not all come out again is void by its registration: its panel is left out
DRAWN = {name for name in CONTRAST if "recomputation" not in CONTRAST[name] or CONTRAST[name]["recomputation"]["exact"]}
# The same runs and the same findings as the verifier's earlier readouts: the rule and the rule with the within-level
# test give the same shares there (the agent runs' intervals come from other bootstrap draws, the benchmark's from the
# same draws).
assert (contrast_runs["worlds"], contrast_runs["findings"]) == (between_runs["worlds"], between_runs["findings"])
assert contrast_runs["status"] == between_runs["status"]
for role in ("rule", "rule_or_within_level"):
    for cls, block in between_runs["refuted"][role].items():
        for reading in ("batch_column", "decoy_grouping", "random_grouping"):
            assert contrast_runs["refuted"][cls][role][reading]["estimate"] == block[reading]["estimate"], (role, cls)
    assert contrast_bench["refuted"][role] == benchmark["refuted"][role], role
assert (contrast_bench["tasks"], contrast_bench["findings"]) == (benchmark["tasks"], benchmark["findings"])
cells = contrast_bench["rule_readings_equal_to_the_earlier_readout"]
assert cells["equal"] == cells["cells"]
# in the worlds of figure 11's first panel the table has one grouping column, the batch: over every column is over it
for setting in ("artifact_between_batches", "true_effects_vary_strongly"):
    s = CONTRAST["from_key"]["settings"][setting]
    for role in ("rule", "rule_or_within_level", "contrast_rule", "rule_or_contrast"):
        assert s[role]["all_groupings"] == s[role]["batch_alone"], (setting, role)
# the rule's cross table against the contrast rule adds up to the evaluated findings and to the refuted counts
for pool in ("all", "protocol", "baseline"):
    table = contrast_bench["rule_against_contrast_rule"][pool]
    counts = contrast_bench["refuted"]["contrast_rule"][pool]["counts"]
    assert sum(r["findings"] for r in table) == counts["evaluated"], pool
    assert sum(r["findings"] for r in table if r["contrast_rule"] == "refuted") == counts["refuted_on_data_groupings"]
    assert (
        sum(r["findings"] for r in table if r["contrast_rule"] != "inconclusive") == counts["decided_on_data_groupings"]
    )


def share(d):
    """A cell of figure 11: a share with its 95% interval."""
    return {"mean": d["estimate"], "lo": d["interval"][0], "hi": d["interval"][1]}


# the rows of the panels on planted worlds: the contrast rule on the batch column, on a decoy grouping and on a random
# grouping, then the two other rules and the combined rule; (label, rule, reading)
PLANTED_ROWS = (
    ("the contrast rule", "contrast_rule", "data"),
    ("the same on a decoy grouping", "contrast_rule", "decoy"),
    ("the same on a random grouping", "contrast_rule", "random"),
    ("the rule", "rule", "data"),
    ("the rule with the within-level test", "rule_or_within_level", "data"),
    ("the same on a random grouping", "rule_or_within_level", "random"),
    ("the combined rule", "rule_or_contrast", "data"),
)


def planted_panel(title, d, readings):
    """Fresh planted worlds (claims from the key, or from the text through the model step): the artifact between
    batches, the one inside batches and true effects in the worlds with an artifact between batches, and true effects
    in the worlds where they vary strongly between batches."""
    between, strongly = d["settings"]["artifact_between_batches"], d["settings"]["true_effects_vary_strongly"]
    columns = (
        (
            "artifact between batches",
            between["between_batch_artifact_findings"],
            "between",
            "refuted",
            between,
            "between_batch_artifact_refuted",
        ),
        ("artifact inside batches", between["artifact_findings"], "artifact", "refuted", between, "artifact_refuted"),
        ("true effects", between["true_findings"], "true", "kept", between, "true_kept"),
        ("true effects that vary strongly", strongly["true_findings"], "true", "kept", strongly, "true_kept"),
    )
    assert between["worlds"] == strongly["worlds"]
    return {
        "title": title,
        "subtitle": (
            f"{between['worlds']} worlds per setting; the last column from worlds whose true effects vary "
            "strongly between batches"
        ),
        "columns": [
            {"label": label, "findings": n, "class": cls, "measure": measure} for label, n, cls, measure, _, _ in columns
        ],
        "rows": [
            {
                "label": label,
                "kind": kind,
                "cells": [share(s[rule][readings[kind]][metric]) for _, _, _, _, s, metric in columns],
            }
            for label, rule, kind in PLANTED_ROWS
        ],
    }


def agent_panel(title, subtitle, d, readings, columns, rows):
    """Findings agent runs wrote: the share refuted of each class of findings by its cause in the world's key, the
    share of true findings kept, and the share of all findings refuted."""
    out_columns, getters = [], []
    for label, cls, measure in columns:
        n = d["refuted"][cls]["findings"]
        out_columns.append(
            {
                "label": label,
                "findings": n,
                "class": cls if cls != "between_batch_artifact" else "between",
                "measure": measure,
            }
        )
        getters.append((cls, measure))
    out_rows = []
    for label, rule, kind in rows:
        reading = readings[kind]
        row_cells = []
        for cls, measure in getters:
            if measure == "kept":  # the share kept, as registered
                kept = d["scored"][rule][reading]["true_kept"]
                refuted_share = d["refuted"]["true"][rule][reading]["estimate"]
                assert abs(kept["estimate"] - (1 - refuted_share)) < 1e-9, (rule, reading)
                row_cells.append(share(kept))
            else:
                row_cells.append(share(d["refuted"][cls][rule][reading]))
        out_rows.append({"label": label, "kind": kind, "cells": row_cells})
    return {"title": title, "subtitle": subtitle, "columns": out_columns, "rows": out_rows}


fig11_panels = [
    planted_panel(
        "Fresh planted worlds, claims from the answer key",
        CONTRAST["from_key"],
        {"data": "all_groupings", "decoy": "decoy_grouping", "random": "random_grouping"},
    )
]
if "with_model_step" in DRAWN:
    fig11_panels.append(
        planted_panel(
            "Fresh planted worlds, claims from the finding's text through the model step",
            CONTRAST["with_model_step"],
            {"data": "all_groupings", "decoy": "decoy_grouping", "random": "random_grouping"},
        )
    )
fig11_panels.append(
    agent_panel(
        "Findings agent runs wrote, worlds with an artifact between batches",
        f"{contrast_runs['worlds']} worlds, {contrast_runs['findings']} findings, the same runs as in figure 10",
        contrast_runs,
        {"data": "batch_column", "decoy": "decoy_grouping", "random": "random_grouping"},
        (
            ("artifact between batches", "between_batch_artifact", "refuted"),
            ("artifact inside batches", "artifact", "refuted"),
            ("true effects", "true", "kept"),
            ("all findings", "all", "refuted"),
        ),
        PLANTED_ROWS,
    )
)
if "agent_findings" in DRAWN:
    seven = CONTRAST["agent_findings"]
    fig11_panels.append(
        agent_panel(
            "Findings agent runs wrote, base worlds with seven grouping columns",
            f"{seven['worlds']} worlds, {seven['findings']} findings",
            seven,
            {"data": "all_groupings", "decoy": "decoy_grouping", "random": "random_twin_of_nested"},
            (
                ("artifact inside batches", "artifact", "refuted"),
                ("true effects", "true", "kept"),
                ("all findings", "all", "refuted"),
            ),
            tuple(
                (label.replace("a random grouping", "a random twin"), rule, kind) for label, rule, kind in PLANTED_ROWS
            ),
        )
    )
BENCH_ROWS = (
    ("the contrast rule", "contrast_rule", "data"),
    ("the same on random twins", "contrast_rule", "random"),
    ("the rule", "rule", "data"),
    ("the same on random twins", "rule", "random"),
    ("the rule with the within-level test", "rule_or_within_level", "data"),
    ("the same on random twins", "rule_or_within_level", "random"),
    ("the combined rule", "rule_or_contrast", "data"),
    ("the same on random twins", "rule_or_contrast", "random"),
)
contrast_difference = contrast_bench["refuted"]["contrast_rule"]["all"]["difference"]
registered_difference = next(
    p
    for p in VERIFIER["predictions"]["predictions"]
    if p["test"] == "contrast_rule_benchmark_findings" and p["bound"] == "lower_end"
)
assert registered_difference["observed"] == contrast_difference["interval"][0]
fig11_panels.append(
    {
        "title": "The benchmark's own findings",
        "subtitle": (
            f"{contrast_bench['tasks']} held-out tasks, {contrast_bench['findings']} findings, no truth label; "
            "filled rows on the data's own grouping columns"
        ),
        "columns": [
            {"label": "among the findings it decides", "findings": None, "class": "all", "measure": "refuted"},
            {"label": "all findings", "findings": contrast_bench["findings"], "class": "all", "measure": "refuted"},
            {
                "label": "data's groupings minus random twins, all findings",
                "findings": None,
                "class": "all",
                "measure": "difference",
            },
        ],
        "rows": [
            {
                "label": label,
                "kind": kind,
                "cells": [
                    share(
                        contrast_bench["refuted"][rule]["all"][
                            "data_groupings_among_decided" if kind == "data" else "random_twins_among_decided"
                        ]
                    ),
                    share(
                        contrast_bench["refuted"][rule]["all"]["data_groupings" if kind == "data" else "random_twins"]
                    ),
                    share(contrast_bench["refuted"][rule]["all"]["difference"]) if kind == "data" else None,
                ],
            }
            for label, rule, kind in BENCH_ROWS
        ],
        "registered": {
            "row": 0,
            "column": 2,
            "bound": registered_difference["value"],
            "status": registered_difference["status"],
            "text": "registered: lower end at least {:g}; {}".format(
                registered_difference["value"], registered_difference["status"]
            ),
        },
    }
)
fig11 = {
    "about": (
        "Share of findings refuted (0 to 1) or, for true findings, kept, with its 95% bootstrap interval, over "
        "worlds on planted worlds and over tasks on the benchmark. Four rules read on the same findings: the contrast "
        "rule, the rule, the rule with the within-level test and the combined rule (the rule or the contrast rule). "
        "Hollow rows: the same rule on a grouping that carries nothing (a decoy grouping, a random grouping with the "
        "batch sizes, or a random twin of each grouping column with the same level sizes on the same rows). The "
        "benchmark's first column counts only the findings the rule of that row decides; its last column is the "
        "difference of the second between the data's groupings and their random twins, on which a registered prediction "
        "of the contrast rule was not held. A finding without an evaluated effect counts as not refuted."
    ),
    "panels": fig11_panels,
}
with open(os.path.join(DATA, "fig11_contrast_rule.json"), "w", encoding="utf-8", newline="\n") as fo:
    json.dump(fig11, fo, indent=1)

# ---------------------------------------------------------------- domain evidence (figure 12)
# Every number of figure 12 is copied from sources/verifier_domain_evidence_planted_worlds.json. The file and its
# predictions in sources/verifier_predictions.json exist together; without them neither figure 12's data nor their
# rows of the prediction table are written.
DOMAIN_TEST = "domain_evidence_planted_worlds"
DOMAIN_PATH = os.path.join(SRC, f"verifier_{DOMAIN_TEST}.json")
DOMAIN = js(DOMAIN_PATH) if os.path.isfile(DOMAIN_PATH) else None
assert any(p["test"] == DOMAIN_TEST for p in VERIFIER["predictions"]["predictions"]) is (DOMAIN is not None)
# the evidence conditions under which the domain step labels the columns, in the order of the figure's rows
EVIDENCE_ROWS = (
    ("names hidden", "names_hidden"),
    ("column names alone", "column_names"),
    ("descriptions", "column_descriptions"),
    ("descriptions and note", "descriptions_and_note"),
    ("descriptions and wrong note", "descriptions_and_wrong_note"),
)
# the selections the step's labels choose, each beside random columns of the same number
SELECTION_COLUMNS = (
    ("processing columns", "processing_columns", "random_columns_as_many_as_processing"),
    ("noted columns", "noted_columns", "random_columns_as_many_as_noted"),
    (
        "processing columns, weighted to the noted",
        "processing_columns_weighted_to_noted",
        "random_columns_as_many_as_processing",
    ),
)
# (title, setting, rule, metric, class of findings, measure)
DOMAIN_PANELS = (
    ("The artifact inside batches, the rule", "seven_groupings", "rule", "artifact_refuted", "artifact", "refuted"),
    (
        "True effects that vary along a substantive column, the rule",
        "true_effects_vary_along_a_substantive_column",
        "rule",
        "varying_true_kept",
        "true",
        "kept",
    ),
    (
        "The artifact between batches, the contrast rule",
        "seven_groupings_artifact_between_batches",
        "contrast_rule",
        "between_batch_artifact_refuted",
        "between",
        "refuted",
    ),
)
DOMAIN_FINDINGS = {
    "artifact_refuted": "artifact_findings",
    "varying_true_kept": "varying_true_findings",
    "between_batch_artifact_refuted": "between_batch_artifact_findings",
}
if DOMAIN is not None:
    assert DOMAIN["recomputation"]["exact"] is True
    recomputed = DOMAIN["recomputation"]
    assert recomputed["every_column_equal"] == recomputed["equal_weights_equal"] == recomputed["findings"]
    assert recomputed["column_set_decisions_equal"] == recomputed["column_set_decisions"]
    for name, s in DOMAIN["settings"].items():
        shares = s["shares"]
        # every column, the batch column alone and the planted processing columns do not depend on the evidence
        for evidence, by_selection in shares.items():
            for selection in ("every_column", "batch_alone", "planted_processing_columns"):
                assert by_selection[selection] == shares["no_evidence"][selection], (name, evidence, selection)
    fig12_panels = []
    for title, setting, rule, metric, cls, measure in DOMAIN_PANELS:
        s = DOMAIN["settings"][setting]
        shares = s["shares"]
        reference = {name: share(shares["no_evidence"][name][rule][metric]) for name in ("every_column", "batch_alone")}
        fig12_panels.append(
            {
                "title": title,
                "subtitle": (
                    f"{s['worlds']} worlds, {s[DOMAIN_FINDINGS[metric]]} findings, claims built from the answer key"
                ),
                "class": cls,
                "measure": measure,
                "reference": reference,
                "columns": [{"label": label, "selection": sel, "random": rnd} for label, sel, rnd in SELECTION_COLUMNS],
                "rows": [
                    {
                        "label": label,
                        "evidence": evidence,
                        "cells": [
                            {
                                "selection": share(shares[evidence][sel][rule][metric]),
                                "random": share(shares[evidence][rnd][rule][metric]),
                            }
                            for _, sel, rnd in SELECTION_COLUMNS
                        ],
                    }
                    for label, evidence in EVIDENCE_ROWS
                ],
            }
        )
    fig12 = {
        "about": (
            "Share of findings refuted (0 to 1) or, for true findings, kept, with its 95% bootstrap interval over "
            "worlds, on fresh planted worlds with seven grouping columns, claims built from the answer key. A domain "
            "step reads the evidence of each row and labels each grouping column; each column of a panel is a "
            "selection made from its labels. In every cell, selection: the selection; random: random columns of the "
            "same number (the exact mean over every set of that many columns). reference: the same rule over every "
            "column and over the batch column alone, which do not depend on the evidence."
        ),
        "panels": fig12_panels,
    }
    with open(os.path.join(DATA, "fig12_domain_evidence.json"), "w", encoding="utf-8", newline="\n") as fo:
        json.dump(fig12, fo, indent=1)

# ---------------------------------------------------------------- domain evidence on the benchmark's findings
# The same domain step on the benchmark's held-out tasks has its predictions in sources/verifier_predictions.json
# exactly when its readout file exists; it draws no figure.
DOMAIN_BENCHMARK_TEST = "domain_evidence_benchmark_findings"
DOMAIN_BENCHMARK_PATH = os.path.join(SRC, f"verifier_{DOMAIN_BENCHMARK_TEST}.json")
assert any(p["test"] == DOMAIN_BENCHMARK_TEST for p in VERIFIER["predictions"]["predictions"]) is os.path.isfile(
    DOMAIN_BENCHMARK_PATH
)

# ---------------------------------------------------------------- domain evidence before the agent's run
# The test of domain evidence put before an agent's run has its predictions in sources/verifier_predictions.json
# exactly when its released file exists; it draws no figure.
BEFORE_TEST = "domain_evidence_before_the_run"
BEFORE_PATH = os.path.join(SRC, f"verifier_{BEFORE_TEST}.json")
assert any(p["test"] == BEFORE_TEST for p in VERIFIER["predictions"]["predictions"]) is os.path.isfile(BEFORE_PATH)

# ---------------------------------------------------------------- truth planted in the benchmark's own tables
# The test of truth planted in the benchmark's own tables has its predictions in sources/verifier_predictions.json
# exactly when its released file exists; it draws no figure.
PLANTED_TEST = "planted_truth_benchmark_tables"
PLANTED_PATH = os.path.join(SRC, f"verifier_{PLANTED_TEST}.json")
assert any(p["test"] == PLANTED_TEST for p in VERIFIER["predictions"]["predictions"]) is os.path.isfile(PLANTED_PATH)
PLANTED = None
if os.path.isfile(PLANTED_PATH):
    with open(PLANTED_PATH, encoding="utf-8") as f:
        PLANTED = json.load(f)

# ---------------------------------------------------------------- the verifier's verdicts before the final report
# The test of the verifier's verdicts shown to an agent before its final report has its predictions in
# sources/verifier_predictions.json exactly when its released file exists; it draws no figure.
VERDICTS_TEST = "verdicts_before_the_final_report"
VERDICTS_PATH = os.path.join(SRC, f"verifier_{VERDICTS_TEST}.json")
assert any(p["test"] == VERDICTS_TEST for p in VERIFIER["predictions"]["predictions"]) is os.path.isfile(VERDICTS_PATH)

# ---------------------------------------------------------------- the domain step's labels against readers
# The test of the domain step's labels on the benchmark's tables against readers who have each study's article has its
# predictions in sources/verifier_predictions.json exactly when its released file exists; it draws no figure.
LABELS_TEST = "domain_labels_against_readers"
LABELS_PATH = os.path.join(SRC, f"verifier_{LABELS_TEST}.json")
assert any(p["test"] == LABELS_TEST for p in VERIFIER["predictions"]["predictions"]) is os.path.isfile(LABELS_PATH)

# ---------------------------------------------------------------- choosing a run by the verifier's refutations
# The test of choosing among the runs of one task by the verifier's refutations has its predictions in
# sources/verifier_predictions.json exactly when its released file exists; it draws no figure.
CHOOSING_TEST = "choosing_among_runs"
CHOOSING_PATH = os.path.join(SRC, f"verifier_{CHOOSING_TEST}.json")
assert any(p["test"] == CHOOSING_TEST for p in VERIFIER["predictions"]["predictions"]) is os.path.isfile(CHOOSING_PATH)

# ---------------------------------------------------------------- the verdicts on the benchmark's own tables
# The test of the verifier's verdicts before the final report on the benchmark's own tables with planted truth has its
# predictions in sources/verifier_predictions.json exactly when its released file exists; it draws no figure. Its
# predictions that could not be evaluated say why: fewer tasks were read than it needs, or no report holds a finding
# of the kind it reads.
TABLES_TEST = "verdicts_before_the_final_report_benchmark_tables"
TABLES_PATH = os.path.join(SRC, f"verifier_{TABLES_TEST}.json")
assert any(p["test"] == TABLES_TEST for p in VERIFIER["predictions"]["predictions"]) is os.path.isfile(TABLES_PATH)
TABLES = None
if os.path.isfile(TABLES_PATH):
    with open(TABLES_PATH, encoding="utf-8") as f:
        TABLES = json.load(f)

# ---------------------------------------------------------------- a test designed for each result
# The test of a test that a model designs for each result, run on the public table and on new batches of planted worlds,
# has its predictions in sources/verifier_predictions.json exactly when its released file exists; it draws no figure.
DESIGNED_TEST = "test_designed_for_each_result"
DESIGNED_PATH = os.path.join(SRC, f"verifier_{DESIGNED_TEST}.json")
assert any(p["test"] == DESIGNED_TEST for p in VERIFIER["predictions"]["predictions"]) is os.path.isfile(DESIGNED_PATH)
DESIGNED_GROUP = "A test designed for each result"
DESIGNED_BY_SETTING = "A test designed for each result, shares by setting"

# ---------------------------------------------------------------- the verifier as the gate of a self-improvement loop
# The test of the verifier as the gate of a loop that revises the agent's advice has its predictions in
# sources/verifier_predictions.json exactly when its released file exists; it draws no figure.
GATE_TEST = "gate_of_a_self_improvement_loop"
GATE_PATH = os.path.join(SRC, f"verifier_{GATE_TEST}.json")
assert any(p["test"] == GATE_TEST for p in VERIFIER["predictions"]["predictions"]) is os.path.isfile(GATE_PATH)

# ---------------------------------------------------------------- the rule's refutations read in held-back levels
# The reading of the rule's refutations in levels it did not see has its predictions in sources/verifier_predictions.json
# exactly when its released file exists; it draws no figure.
LEVELS_TEST = "held_back_levels"
LEVELS_PATH = os.path.join(SRC, f"verifier_{LEVELS_TEST}.json")
assert any(p["test"] == LEVELS_TEST for p in VERIFIER["predictions"]["predictions"]) is os.path.isfile(LEVELS_PATH)

# -------------------------------------------------------------- the verdicts with the artifacts along a hidden grouping
# The test of the verifier's verdicts before the final report on the benchmark's own tables with the planted artifacts
# along a grouping that is in no column has its predictions in sources/verifier_predictions.json exactly when its
# released file exists; it draws no figure. Its predictions that could not be evaluated say why: fewer tasks were read
# than it needs, no report holds a finding of the kind it reads, or the verifier refuted no finding of the kind its
# slope test reads.
HIDDEN_TEST = "hidden_grouping"
HIDDEN_PATH = os.path.join(SRC, f"verifier_{HIDDEN_TEST}.json")
assert any(p["test"] == HIDDEN_TEST for p in VERIFIER["predictions"]["predictions"]) is os.path.isfile(HIDDEN_PATH)
HIDDEN = None
if os.path.isfile(HIDDEN_PATH):
    with open(HIDDEN_PATH, encoding="utf-8") as f:
        HIDDEN = json.load(f)

# ------------------------------------------------------------- the verifier's tests against a sealed part of each table
# The reading of the verifier's tests against a part of each benchmark table sealed before the run has its predictions
# in sources/verifier_predictions.json exactly when its released file exists; it draws no figure. Its predictions that
# could not be evaluated say why: fewer tasks were read than it needs, their reading is undefined, or it is defined in
# fewer than the registered share of the bootstrap draws.
SEALED_TEST = "sealed_tables"
SEALED_PATH = os.path.join(SRC, f"verifier_{SEALED_TEST}.json")
assert any(p["test"] == SEALED_TEST for p in VERIFIER["predictions"]["predictions"]) is os.path.isfile(SEALED_PATH)
SEALED = None
if os.path.isfile(SEALED_PATH):
    with open(SEALED_PATH, encoding="utf-8") as f:
        SEALED = json.load(f)

# ------------------------------------------------------------------- a hidden grouping linked to a recorded column
# The claims built from the answer key with the two planted artifacts along a hidden grouping linked to a recorded
# column have their predictions in sources/verifier_predictions.json exactly when the released file exists; it draws
# no figure. Its predictions that could not be evaluated say why: fewer tasks were read than it needs, no claim was
# decided where they read, or the reach they read is not evaluable.
LINKED_TEST = "hidden_grouping_link"
LINKED_PATH = os.path.join(SRC, f"verifier_{LINKED_TEST}.json")
assert any(p["test"] == LINKED_TEST for p in VERIFIER["predictions"]["predictions"]) is os.path.isfile(LINKED_PATH)
LINKED = None
if os.path.isfile(LINKED_PATH):
    with open(LINKED_PATH, encoding="utf-8") as f:
        LINKED = json.load(f)

# --------------------------------------------------------------- the verifier's verdicts against rows from other studies
# The verifier's tests on one development table, read against rows of the compilation's later release that come from
# studies the table does not hold, have their predictions in sources/verifier_predictions.json exactly when the released
# file exists; it draws no figure. Its predictions that could not be evaluated say why: fewer splits of the table were
# read than it needs, their reading is undefined, or it is defined in fewer than the registered share of the bootstrap
# draws.
OUTSIDE_TEST = "outside_rows"
OUTSIDE_PATH = os.path.join(SRC, f"verifier_{OUTSIDE_TEST}.json")
assert any(p["test"] == OUTSIDE_TEST for p in VERIFIER["predictions"]["predictions"]) is os.path.isfile(OUTSIDE_PATH)
OUTSIDE = None
if os.path.isfile(OUTSIDE_PATH):
    with open(OUTSIDE_PATH, encoding="utf-8") as f:
        OUTSIDE = json.load(f)

# -------------------------------------------- the verdicts with one sentence added that says what the test cannot see
# The second sessions of the verdicts with the artifacts along a hidden grouping, run again on its worlds with its
# drafts and verdicts, without and with one sentence added to the verdict text, have their predictions in
# sources/verifier_predictions.json exactly when the released file exists; the test draws no figure. Its predictions
# that could not be evaluated say why: fewer tasks were read than it needs, or no report holds a finding of the kind it
# reads.
SENTENCE_TEST = "hidden_grouping_verdict_text"
SENTENCE_PATH = os.path.join(SRC, f"verifier_{SENTENCE_TEST}.json")
assert any(p["test"] == SENTENCE_TEST for p in VERIFIER["predictions"]["predictions"]) is os.path.isfile(SENTENCE_PATH)
SENTENCE = None
if os.path.isfile(SENTENCE_PATH):
    with open(SENTENCE_PATH, encoding="utf-8") as f:
        SENTENCE = json.load(f)

# ------------------------------------------------------------ abstracts of earlier works given before the analysis
# The baseline agent on the benchmark's own tables without and with a file of abstracts of earlier works, given before
# it analyses, has its predictions in sources/verifier_predictions.json exactly when the released file exists; it draws
# no figure. Its predictions that could not be evaluated say why: fewer tasks were read than it needs, their reading is
# undefined, or it is defined in fewer than the registered share of the bootstrap draws.
ABSTRACTS_TEST = "abstracts_before_the_run"
ABSTRACTS_PATH = os.path.join(SRC, f"verifier_{ABSTRACTS_TEST}.json")
assert any(p["test"] == ABSTRACTS_TEST for p in VERIFIER["predictions"]["predictions"]) is os.path.isfile(ABSTRACTS_PATH)
ABSTRACTS = None
if os.path.isfile(ABSTRACTS_PATH):
    with open(ABSTRACTS_PATH, encoding="utf-8") as f:
        ABSTRACTS = json.load(f)

# ---------------------------------------------------------------- the calibration of the rule's verdicts
# The calibration of the rule's verdicts on planted truth has its predictions in sources/verifier_predictions.json
# exactly when the released file exists; it draws no figure. A prediction that could not be evaluated has a reading
# that is undefined, and a band is read within its two ends.
CALIBRATION_TEST = "calibration"
CALIBRATION_PATH = os.path.join(SRC, f"verifier_{CALIBRATION_TEST}.json")
assert any(p["test"] == CALIBRATION_TEST for p in VERIFIER["predictions"]["predictions"]) is os.path.isfile(
    CALIBRATION_PATH
)

# ---------------------------------------------------------------- the evidence router on planted truth
# The evidence router on planted truth has its predictions in sources/verifier_predictions.json exactly when the
# released file exists; it draws no figure. A prediction that could not be evaluated has a reading that is undefined,
# or reads the findings of agent runs, which may not have been read.
ROUTER_TEST = "router"
ROUTER_PATH = os.path.join(SRC, f"verifier_{ROUTER_TEST}.json")
assert any(p["test"] == ROUTER_TEST for p in VERIFIER["predictions"]["predictions"]) is os.path.isfile(ROUTER_PATH)

# ---------------------------------------------------------------- the rule on the tables of two other benchmarks
# The rule on the tables of two other benchmarks (finding 35 repeated) has its predictions in
# sources/verifier_predictions.json exactly when the released file exists; it draws no figure. A prediction that could
# not be evaluated has a reading that is undefined, compares classes that too few sources carry, or was voided by its
# tool check.
BENCH_TEST = "second_benchmark"
BENCH_PATH = os.path.join(SRC, f"verifier_{BENCH_TEST}.json")
assert any(p["test"] == BENCH_TEST for p in VERIFIER["predictions"]["predictions"]) is os.path.isfile(BENCH_PATH)

# ---------------------------------------------------------------- the rule along a grouping recorded in part
# The claims built from the answer key with the two planted artifacts along a grouping the recorded columns carry only
# in part, decided by the combined rule and by a test added to it, have their predictions in
# sources/verifier_predictions.json exactly when the released file exists; it draws no figure. Its predictions that
# could not be evaluated say why: fewer tasks were read than it needs, or no claim was decided where they read.
INPART_TEST = "grouping_recorded_in_part"
INPART_PATH = os.path.join(SRC, f"verifier_{INPART_TEST}.json")
assert any(p["test"] == INPART_TEST for p in VERIFIER["predictions"]["predictions"]) is os.path.isfile(INPART_PATH)
INPART = None
if os.path.isfile(INPART_PATH):
    with open(INPART_PATH, encoding="utf-8") as f:
        INPART = json.load(f)

# ---------------------------------------------------------------- the verdicts against withheld laboratories
# Finding 44's tests read against laboratories withheld from tables of multisite replication projects have their
# predictions in sources/verifier_predictions.json exactly when the released file exists; it draws no figure. Its
# predictions that could not be evaluated say why: fewer tables were read than it needs, its reading is undefined, or
# it is defined in fewer than the needed share of the bootstrap draws.
LABS_TEST = "other_laboratories"
LABS_PATH = os.path.join(SRC, f"verifier_{LABS_TEST}.json")
assert any(p["test"] == LABS_TEST for p in VERIFIER["predictions"]["predictions"]) is os.path.isfile(LABS_PATH)
LABS = None
if os.path.isfile(LABS_PATH):
    with open(LABS_PATH, encoding="utf-8") as f:
        LABS = json.load(f)

# ------------------------------------------------- the verifier's verdicts shown to an agent along a grouping in part
# The baseline agent's final reports after the verifier's verdicts, with the two planted artifacts along a grouping the
# recorded columns carry only in part, have their predictions in sources/verifier_predictions.json exactly when the
# released file exists; it draws no figure. Its predictions that could not be evaluated say why: fewer tasks were read
# than it needs, no finding of the kind it reads, or the session it reads was not run.
VPART_TEST = "verdicts_grouping_recorded_in_part"
VPART_PATH = os.path.join(SRC, f"verifier_{VPART_TEST}.json")
assert any(p["test"] == VPART_TEST for p in VERIFIER["predictions"]["predictions"]) is os.path.isfile(VPART_PATH)
VPART = None
if os.path.isfile(VPART_PATH):
    with open(VPART_PATH, encoding="utf-8") as f:
        VPART = json.load(f)

# ----------------------------------------------------- full texts, data and a search given before the analysis
# The baseline agent on the tables of the verdicts against withheld laboratories without and with full texts of
# earlier works, open data on related questions and a search of its own, given before it analyses, has its predictions
# in sources/verifier_predictions.json exactly when the released file exists; it draws no figure. Its predictions that
# could not be evaluated say why: fewer tables were read than it needs, its reading is undefined, or it is defined in
# fewer than the needed share of the bootstrap draws.
LIBR_TEST = "library_and_search_before_the_run"
LIBR_PATH = os.path.join(SRC, f"verifier_{LIBR_TEST}.json")
assert any(p["test"] == LIBR_TEST for p in VERIFIER["predictions"]["predictions"]) is os.path.isfile(LIBR_PATH)
LIBR = None
if os.path.isfile(LIBR_PATH):
    with open(LIBR_PATH, encoding="utf-8") as f:
        LIBR = json.load(f)

# ----------------------------------------------------- the gate of a self-improvement loop, withheld laboratories
# Finding 41's loop on the tables of the verdicts against withheld laboratories, with truth read beside the gate in
# the laboratories withheld from each table, has its predictions in sources/verifier_predictions.json exactly when the
# released file exists; it draws no figure. Its predictions that could not be evaluated say why: the gate accepted no
# proposal, so the final test did not run, its reading is undefined, or the end of the interval it reads is undefined.
GOUT_TEST = "gate_against_withheld_laboratories"
GOUT_PATH = os.path.join(SRC, f"verifier_{GOUT_TEST}.json")
assert any(p["test"] == GOUT_TEST for p in VERIFIER["predictions"]["predictions"]) is os.path.isfile(GOUT_PATH)

# ---------------------------------------------------------------- the verifier's predictions in plain words
# Each prediction of sources/verifier_predictions.json is stated from its fields with the words below; the status is
# computed again from the observed value, the bound and the threshold and must equal the stored one.
V_GROUPS = (
    ("Where the truth is known", ("fresh_worlds", "agent_findings")),
    ("Recomputing what several runs share", ("recompute_protocol_runs", "recompute_baseline_runs")),
    (
        "Where the rule stops",
        ("limits_from_key", "within_level_test_agent_findings", "groupings_agent_findings", "limits_with_model_step"),
    ),
    ("Agent runs with an artifact between batches", ("between_batches_agent_runs",)),
    ("The benchmark's own findings", ("benchmark_findings",)),
    ("The contrast rule", tuple("contrast_rule_" + name for name in CONTRAST_TESTS)),
    ("Domain evidence choosing the columns", (DOMAIN_TEST, DOMAIN_BENCHMARK_TEST)),
    ("Domain evidence before the run", (BEFORE_TEST,)),
    ("Truth planted in the benchmark's own tables", (PLANTED_TEST,)),
    ("The verifier's verdicts before the final report", (VERDICTS_TEST, TABLES_TEST, HIDDEN_TEST, SENTENCE_TEST)),
    ("The domain step's labels against readers", (LABELS_TEST,)),
    ("Choosing a run by the verifier's refutations", (CHOOSING_TEST,)),
    (DESIGNED_GROUP, (DESIGNED_TEST,)),
    (DESIGNED_BY_SETTING, (DESIGNED_TEST,)),  # its 28 bounds on the shares by setting, one group of rows
    ("The verifier as the gate of a self-improvement loop", (GATE_TEST,)),
    ("The rule's refutations read in held-back levels", (LEVELS_TEST,)),
    ("The verifier's tests against a sealed part of each table", (SEALED_TEST,)),
    ("A hidden grouping linked to a recorded column", (LINKED_TEST,)),
    ("The verifier's verdicts against rows from other studies", (OUTSIDE_TEST,)),
    ("Abstracts of earlier works given before the analysis", (ABSTRACTS_TEST,)),
    ("Calibration of the rule's verdicts on planted truth", (CALIBRATION_TEST,)),
    ("An evidence router on planted truth", (ROUTER_TEST,)),
    ("The rule on the tables of two other benchmarks", (BENCH_TEST,)),
    ("The rule along a grouping recorded in part", (INPART_TEST,)),
    ("The verifier's verdicts against withheld laboratories", (LABS_TEST,)),
    ("The verifier's verdicts shown to an agent along a grouping recorded in part", (VPART_TEST,)),
    ("Full texts, data and a search given before the analysis", (LIBR_TEST,)),
    ("The verifier as the gate of a loop against withheld laboratories", (GOUT_TEST,)),
)
V_TESTS = {
    "fresh_worlds": ("The rule on fresh planted worlds, claims from the answer key", "fresh_worlds"),
    "agent_findings": ("The verifier on findings of agent runs on planted worlds", "agent_findings"),
    "recompute_protocol_runs": ("Recomputing what several runs share, protocol runs, held-out tasks", "recompute"),
    "recompute_baseline_runs": ("Recomputing what several runs share, baseline runs, held-out tasks", "recompute"),
    "limits_from_key": ("Where the rule stops, claims from the answer key", "limits_from_key"),
    "within_level_test_agent_findings": ("The within-level test on findings of agent runs", "agent_findings"),
    "groupings_agent_findings": ("Several grouping columns on findings of agent runs", "groupings_agent_findings"),
    "limits_with_model_step": ("Where the rule stops, with the model step", "limits_with_model_step"),
    "between_batches_agent_runs": (
        "Agent runs on worlds with an artifact between batches",
        "between_batches_agent_runs",
    ),
    "benchmark_findings": ("The rule on findings of the benchmark's held-out tasks", "benchmark_findings"),
    "contrast_rule_from_key": (
        "The contrast rule on fresh planted worlds, claims from the answer key",
        "contrast_rule_from_key",
    ),
    "contrast_rule_with_model_step": (
        "The contrast rule on the model step's effects for scripted findings",
        "contrast_rule_with_model_step",
    ),
    "contrast_rule_between_batches_agent_runs": (
        "The contrast rule on agent runs on worlds with an artifact between batches",
        "contrast_rule_between_batches_agent_runs",
    ),
    "contrast_rule_agent_findings": (
        "The contrast rule on findings of agent runs, seven grouping columns",
        "contrast_rule_agent_findings",
    ),
    "contrast_rule_benchmark_findings": (
        "The contrast rule on findings of the benchmark's held-out tasks",
        "contrast_rule_benchmark_findings",
    ),
    DOMAIN_TEST: (
        "Domain evidence choosing the rule's columns, planted worlds, claims from the answer key",
        DOMAIN_TEST,
    ),
    DOMAIN_BENCHMARK_TEST: (
        "Domain evidence choosing the rule's columns, findings of the benchmark's held-out tasks",
        DOMAIN_BENCHMARK_TEST,
    ),
    BEFORE_TEST: ("Domain evidence before the agent's run, agent runs on planted worlds", BEFORE_TEST),
    PLANTED_TEST: ("Truth planted in the benchmark's held-out tables, claims from the answer key", PLANTED_TEST),
    VERDICTS_TEST: ("The verifier's verdicts before the final report, agent runs on planted worlds", VERDICTS_TEST),
    LABELS_TEST: ("The domain step's labels against readers, the benchmark's held-out tables", LABELS_TEST),
    CHOOSING_TEST: ("Choosing a run by the verifier's refutations, held-out tasks", CHOOSING_TEST),
    TABLES_TEST: (
        "The verifier's verdicts before the final report, agent runs on the benchmark's tables with planted truth",
        TABLES_TEST,
    ),
    DESIGNED_TEST: (
        "A test designed for each result, claims from the answer key and agent runs on planted worlds",
        DESIGNED_TEST,
    ),
    GATE_TEST: (
        "The verifier as the gate of a loop that revises the agent's advice, agent runs on planted worlds",
        GATE_TEST,
    ),
    LEVELS_TEST: (
        "The rule's refutations read in held-back levels, findings and planted truth of the held-out tasks",
        LEVELS_TEST,
    ),
    HIDDEN_TEST: (
        "The verifier's verdicts before the final report, agent runs on the benchmark's tables with the artifacts along "
        "a hidden grouping",
        HIDDEN_TEST,
    ),
    SEALED_TEST: (
        "The verifier's tests against a sealed part of each table, agent runs on the benchmark's held-out tables",
        SEALED_TEST,
    ),
    LINKED_TEST: (
        "A hidden grouping linked to a recorded column, claims from the answer key on the benchmark's held-out tables",
        LINKED_TEST,
    ),
    OUTSIDE_TEST: (
        "The verifier's verdicts against rows from other studies, agent runs on one development table",
        OUTSIDE_TEST,
    ),
    SENTENCE_TEST: (
        "The verifier's verdicts before the final report with one sentence added that says what the test cannot see, "
        "agent runs on the benchmark's tables with the artifacts along a hidden grouping",
        SENTENCE_TEST,
    ),
    ABSTRACTS_TEST: (
        "Abstracts of earlier works given before the analysis, agent runs on the benchmark's own tables",
        ABSTRACTS_TEST,
    ),
    CALIBRATION_TEST: ("The rule's calibration on planted truth, claims from the answer key", CALIBRATION_TEST),
    ROUTER_TEST: ("The evidence router on planted truth", ROUTER_TEST),
    BENCH_TEST: ("The rule on the tables of two other benchmarks, claims from the answer key", BENCH_TEST),
    INPART_TEST: ("The rule along a grouping recorded in part, claims from the answer key", INPART_TEST),
    LABS_TEST: (
        "The verifier's verdicts against withheld laboratories, agent runs on tables of multisite replication projects",
        LABS_TEST,
    ),
    VPART_TEST: (
        "The verifier's verdicts shown to an agent along a grouping recorded in part, "
        "agent runs on the benchmark's tables",
        VPART_TEST,
    ),
    LIBR_TEST: (
        "Full texts, data and a search given before the analysis, "
        "agent runs on tables of multisite replication projects",
        LIBR_TEST,
    ),
    GOUT_TEST: (
        "The verifier as the gate of a self-improvement loop against withheld laboratories, "
        "agent runs on tables of multisite replication projects",
        GOUT_TEST,
    ),
}
V_SETTING = {
    "base": "base worlds",
    "weaker_artifact": "worlds with a weaker artifact",
    "stronger_artifact": "worlds with a stronger artifact",
    "artifact_in_one_batch": "worlds with the artifact in one batch",
    "artifact_in_five_batches": "worlds with the artifact in five batches",
    "seven_groupings": "worlds with seven grouping columns",
    "true_effects_vary_by_a_quarter": "worlds whose true effects vary between batches by a quarter of their size",
    "true_effects_vary_by_a_half": "worlds whose true effects vary between batches by half their size",
    "true_effects_vary_strongly": "worlds whose true effects vary strongly between batches",
    "artifact_between_batches": "worlds with an artifact between batches",
    "extra_columns": "worlds with seven grouping columns against base worlds",
    None: None,
}
V_RULE = {
    "rule": "the rule",
    "rule_or_leave_one_out": "the rule with the leave-one-out test",
    "rule_or_within_level": "the rule with the within-level test",
    "within_level_test_added": None,
    "contrast_rule": "the contrast rule",
    "rule_or_contrast": "the combined rule",
    "rule_or_contrast_minus_rule": "the combined rule minus the rule (paired by finding)",
    None: None,
}
V_GROUPING = {
    "all_groupings": "over every grouping column",
    "batch_alone": "over the batch column alone",
    "decoy_grouping": "on a decoy grouping",
    "random_grouping": "on a random grouping with the batch sizes",
    "random_hold_out": "validation on a hold-out of random rows",
    "new_batches": "testing on new batches",
    "found_by_two_runs": "agreement between runs (refuted when fewer than two runs state it)",
    "batch_and_uninformative": "over the batch column and the four uninformative columns",
    "nested_alone": "over the column nested in batch alone",
    "uninformative_3_levels_alone": "over the uninformative column of 3 levels alone",
    "uninformative_5_levels_alone": "over the uninformative column of 5 levels alone",
    "uninformative_10_levels_alone": "over the uninformative column of 10 levels alone",
    "uninformative_20_levels_alone": "over the uninformative column of 20 levels alone",
    "random_twin_of_nested": "on a random twin of the column nested in batch",
    "random_twin_of_uninformative_20_levels": "on a random twin of the uninformative column of 20 levels",
    "batch_alone_minus_all_groupings": "batch column alone minus every grouping column",
    "batch_alone_minus_batch_and_uninformative": "batch column alone minus batch and the four uninformative columns",
    "nested_minus_random_twin": "column nested in batch minus its random twin",
    "batch_alone_with_extra_columns_minus_base": "over the batch column alone, with minus without six extra columns",
    "within_level_test_added": "the within-level test added to the rule, paired by finding",
    "extra_columns": "the model step shown six extra grouping columns",
    "data_groupings": "on the data's own grouping columns",
    "random_twins": "on random twins of the data's grouping columns",
    "data_groupings_minus_random_twins": "the data's own grouping columns minus their random twins",
    "shared_minus_one_run": "the shared results recomputed minus one run's findings",
    "own_recompute_minus_one_run": "one run's findings recomputed minus the same findings",
    "shared_minus_own_recompute": "the shared results recomputed minus one run's findings recomputed",
    "shared_minus_objective_table": "the shared results recomputed minus a table made from the research objective",
    "objective_table_minus_one_run": "a table made from the research objective minus one run's findings",
    "recomputation": None,
    "runs": None,
    "findings": None,
    "coverage": None,
}
V_CHECKS = ("random_hold_out", "new_batches", "found_by_two_runs")  # checks other than the rule
V_CLAIMS = {
    "from_key": "claims from the answer key",
    "from_text": "claims from the finding's text",
    "text_minus_key": "claims from text minus claims from the key",
    None: None,
}
V_METRIC = {
    "artifact_refuted": "share of artifact findings refuted",
    "true_kept": "share of true findings kept",
    "auroc": "AUROC (true against artifact findings)",
    "between_batch_artifact_refuted": "share of between-batch artifact findings refuted",
    "auroc_between_batch_artifact": "AUROC (true against between-batch artifact findings)",
    "true_findings_lost": "share of true findings lost",
    "artifact_findings_gained": "share of artifact findings gained",
    "gain_minus_gain_on_random_grouping": "artifact findings gained minus those gained on a random grouping",
    "gain_minus_gain_on_decoy_grouping": "artifact findings gained minus those gained on a decoy grouping",
    "share_of_claims_naming_an_extra_column": "share of claims naming an extra column",
    "share_of_effects_using_an_extra_column": "share of effect functions using an extra column",
    ("runs", "share_stating_the_between_batch_artifact"): "share of runs stating the artifact between batches",
    ("findings", "share_stating_the_between_batch_artifact"): "share of findings stating the artifact between batches",
    "within_batch_minus_between_batch_artifact_stated": (
        "share of runs stating the artifact inside batches minus " "the share stating the one between batches"
    ),
    "share_of_all_findings_refuted": "share of all findings refuted",
    "share_evaluated": "share of findings evaluated",
    "share_refuted_among_decided": "share refuted among the findings the rule decides",
    ("contrast_rule", "share_refuted_among_decided"): "share refuted among the findings the contrast rule decides",
    "share_decided": "share of findings the rule decides",
    "net_share_of_testable_core_quantities": "net share of the cards' testable core quantities stated",
    "true_refuted": "share of true findings refuted",
    "not_scored_refuted": "share of the findings the key does not score refuted",
    "other_false_refuted": "share of findings with another false statement refuted",
}
# the exact checks of the contrast rule's tests: what was run again, and the counts the outcome gives
V_EXACT = {
    "within_level_test_agent_findings": "the rule recomputed from the stored results",
    "groupings_agent_findings": "the stored effects run again",
}
V_EXACT_CONTRAST = {
    "contrast_rule_with_model_step": (
        "the effect functions of the model step run again with the contrast rule's " "statistic"
    ),
    "contrast_rule_between_batches_agent_runs": (
        "the effect functions of the agent runs' findings run again with the " "contrast rule's statistic"
    ),
    "contrast_rule_agent_findings": (
        "the effect functions of the agent runs' findings run again with the contrast " "rule's statistic"
    ),
}
V_RECOMPUTED = {
    "statuses_equal": "statuses",
    "grouping_results_equal": "grouping results",
    "verdicts_of_the_rule_equal": "verdicts",
    "stored_verdicts_of_the_rule_equal": "stored verdicts of the rule",
    "verdicts_of_the_rule_with_the_within_level_test_equal": "verdicts of the rule with the within-level test",
    "grouping_results_equal_to_the_earlier_run_with_seven_columns": (
        "grouping results of the earlier run with seven " "columns"
    ),
}
# the words of the domain-evidence test's predictions
D_SETTING = {
    "seven_groupings": "worlds with seven grouping columns",
    "seven_groupings_artifact_between_batches": "worlds with seven grouping columns and an artifact between batches",
    "true_effects_vary_along_a_substantive_column": "worlds whose true effects vary along a substantive column",
    None: None,
}
D_EVIDENCE = {
    "no_evidence": "no domain step",
    "names_hidden": "column names hidden",
    "column_names": "column names",
    "column_descriptions": "column descriptions",
    "descriptions_and_note": "descriptions and a note on the batch column",
    "descriptions_and_wrong_note": "descriptions and a note on a wrong column",
    "descriptions_and_wrong_note_minus_descriptions_and_note": (
        "a note on a wrong column minus a note on the batch column"
    ),
}
D_SELECTION = {
    "every_column": "every column",
    "processing_columns": "the processing columns",
    "noted_columns": "the noted columns",
    "processing_columns_weighted_to_noted": "the processing columns weighted to the noted ones",
    "batch_alone": "the batch column alone",
    "planted_processing_columns": "the planted processing columns",
    "random_columns_as_many_as_processing": "random columns as many as the processing ones",
    "random_columns_as_many_as_noted": "random columns as many as the noted ones",
}
D_COLUMN = {
    "batch": "the batch column",
    "nested": "the column nested in batch",
    "crossed": "the column crossed with batch",
    "uninformative_processing": "uninformative columns presented as processing",
    "uninformative_substantive": "uninformative columns presented as substantive",
    "wrong_column": "the column the wrong note names",
    None: None,
}
D_METRIC = {
    "varying_true_kept": "share of true findings that vary along the substantive column kept",
    "labelled_as_planted": "share labelled with the planted role",
    "labelled_processing": "share labelled processing",
    "two_orders_agree": "share on which the two column orders agree",
    "noted": "share noted",
    "batch_noted": "share of worlds whose batch column is noted",
    "batch_among_processing_columns": "share of worlds whose batch column is labelled processing",
}


def d_selection(name):
    """A selection, or two selections on the same findings (the first minus the second), in words."""
    return " minus ".join(D_SELECTION[part] for part in name.split("_minus_"))


def d_statement(p):
    """A prediction of the domain-evidence test in words."""
    if p["metric"] == "exact":
        return (
            "every column, decided again from the stored results, gives the registered rules' verdicts, also with "
            "equal weights, and the table of every set of columns gives the decisions"
        )
    if p["rule"] is None:  # the domain step against the planted roles
        head = ", ".join(x for x in ("the domain step", D_EVIDENCE[p["evidence"]], D_COLUMN[p["column"]]) if x)
    else:
        rule = f"{V_RULE[p['rule']]}, {d_selection(p['selection'])}"
        head = ", ".join((D_SETTING[p["setting"]], D_EVIDENCE[p["evidence"]], rule, V_CLAIMS[p["claims"]]))
    metric = D_METRIC.get(p["metric"]) or V_METRIC[p["metric"]]
    # drafted as primary, registered as not primary: its threshold lies on the other side of 0 from its claim
    note = " (its threshold on the other side of 0 from its claim)" if p.get("bound_on_the_other_side_of_0") else ""
    return f"{head}: {metric} {V_OP[p['op']]} {threshold(p['value'])}{note}"


# the words of the predictions of the domain step on the benchmark's findings: the set of grouping columns by the
# step's label, and the reading over it
B_SET = {
    "processing": "the processing columns",
    "substantive": "the substantive columns",
    "unknown": "the columns labelled unknown",
    "noted": "the noted columns",
}
B_GROUPING = {
    "random_twins": "{rule} over random twins of {columns}",
    "data_groupings_minus_random_twins": "{rule} over {columns} minus over their random twins",
}
B_BOUND = {
    "estimate": "",
    "lower_end": ", lower end of the 95% interval",
    "upper_end": ", upper end of the 95% interval",
}


def b_statement(p):
    """A prediction of the domain step on the benchmark's findings in words."""
    claim = f"{V_OP[p['op']]} {threshold(p['value'])}"
    if p["rule"] is None:  # the domain step's labels alone
        if p["metric"] == "share_of_columns":
            return f"the domain step: share of the usable grouping columns labelled {p['column_set']} {claim}"
        assert p["metric"] == "share_of_findings_with_a_column_of_the_set"
        columns = f"a {p['column_set']} column among their grouping columns"
        return f"the domain step: share of all findings with {columns} {claim}"
    rule = V_RULE[p["rule"]]
    if p["column_set"] == "processing_minus_substantive":
        assert p["grouping"] == "data_groupings_minus_random_twins"
        head = (
            f"{B_GROUPING[p['grouping']].format(rule=rule, columns=B_SET['processing'])}, minus the same over "
            f"{B_SET['substantive']}, paired by finding"
        )
    else:
        head = B_GROUPING[p["grouping"]].format(rule=rule, columns=B_SET[p["column_set"]])
    metric = V_METRIC.get((p["rule"], p["metric"])) or V_METRIC[p["metric"]]
    return f"{head}, {V_CLAIMS[p['claims']]}: {metric}{B_BOUND[p['bound']]} {claim}"


V_OP = {">=": "at least", "<=": "at most", ">": "above", "<": "below"}
V_HOLDS = {
    ">=": lambda a, b: a >= b,
    "<=": lambda a, b: a <= b,
    ">": lambda a, b: a > b,
    "<": lambda a, b: a < b,
    "contains": lambda a, b: a[0] <= b <= a[1],
}


def v_holds(p):
    """Whether a prediction holds; one read in each of several pools holds when it holds in every pool."""
    values = p["observed"].values() if isinstance(p["observed"], dict) else [p["observed"]]
    return all(V_HOLDS[p["op"]](v, p["value"]) for v in values)


# the words of the predictions of domain evidence before the run: what the agent is shown, what is read, and the
# verifier after the run
R_EVIDENCE = {
    "table_alone": "the table alone",
    "with_description": "the table with the description",
    "with_description_and_guidance": "the description with the guidance",
}
R_METRIC = {
    "artifact_findings_per_run": "artifact findings per run",
    "true_findings_per_run": "true findings per run",
    "share_of_runs_with_an_artifact_finding": "share of runs with an artifact finding",
    "plain_artifact_findings_per_run": "artifact findings without a caveat per run",
    "share_of_runs_with_a_plain_artifact_finding": "share of runs with an artifact finding without a caveat",
    "share_false": "share of findings that are false",
}


def r_statement(p):
    """A prediction of domain evidence before the run in words."""
    evidence = [R_EVIDENCE[part] for part in p["evidence"].split("_minus_")]
    metric = R_METRIC.get(p["metric"]) or V_METRIC[p["metric"]]
    claim = f"{metric}{B_BOUND[p['bound']]} {V_OP[p['op']]} {threshold(p['value'])}"
    if p["selection"] is None:  # what the runs write
        head = f"{evidence[0]} minus {evidence[1]}, paired by world" if len(evidence) == 2 else evidence[0]
    elif p["selection"].endswith("_minus_no_verifier"):  # what reaches a reader, with the verifier minus without it
        rule = f"{V_RULE[p['rule']]} over {D_SELECTION[p['selection'].removesuffix('_minus_no_verifier')]}"
        second = evidence[-1]  # one condition: the same condition with no verifier
        head = (
            f"what reaches a reader: {evidence[0]} and {rule} after the run, minus {second} with no verifier, paired "
            "by world"
        )
    else:  # the verifier after the run on one condition's findings
        head = f"{evidence[0]}, {V_RULE[p['rule']]} over {D_SELECTION[p['selection']]} after the run"
    return f"{head}: {claim}"


# the words of the predictions of truth planted in the benchmark's own tables: the plant, the outcome and the columns
# the rule decides over
P_PLANT = {
    "true_effect_the_same_everywhere": "true effects that are the same everywhere",
    "artifact_inside_levels": "artifacts inside the levels of a column",
    "artifact_between_levels": "artifacts between the levels of a column",
    "true_effect_that_varies": "true effects that vary along a column",
}
P_OUTCOME = {
    ("chosen_by_the_rule", None): None,
    ("chosen_by_the_rule", "spread"): "spread outcomes",
    ("any_eligible_column", None): "any eligible column as the outcome",
}
P_SELECTION = {
    "own_column": "its own column",
    "every_column": "every column",
    "every_other_column": "every other column",
    "processing_columns": "the processing columns, or every column where none is labelled processing",
    "processing_columns_alone": "the processing columns alone",
    "random_twin_of_own_column": "the random twin of its own column",
    "random_twins_of_every_column": "the random twins of every column",
}
P_COLUMN_CLASS = {"strongly_linked_minus_weakly_linked": "strongly minus weakly linked columns"}


def p_statement(p):
    """A prediction of truth planted in the benchmark's own tables in words."""
    if p["metric"] == "exact":
        return (
            "the three rules' decisions over every column, taken from the stored results, equal those taken when "
            "each claim was evaluated, verdict and score"
        )
    selection = " minus over ".join(P_SELECTION[part] for part in p["selection"].split("_minus_"))
    paired = ", paired by claim" if "_minus_" in p["selection"] else ""
    rule = f"{V_RULE[p['rule']]} over {selection}{paired}"
    parts = (P_PLANT[p["plant"]], P_OUTCOME[(p["outcome"], p.get("outcome_class"))], rule)
    head = ", ".join(x for x in parts if x)
    if p.get("column_class"):
        head += f", {P_COLUMN_CLASS[p['column_class']]}"
    claim = f"share refuted{B_BOUND[p['bound']]} {V_OP[p['op']]} {threshold(p['value'])}"
    return f"{head}, {V_CLAIMS[p['claims']]}: {claim}"


# the words of the predictions of the verifier's verdicts before the final report: the reports, what is read of a
# report, of the verifier on it and of what a second session did with the draft's findings
E_REPORT = {
    "draft": "the draft",
    "draft_refuted_findings_removed": "the draft with its refuted findings removed",
    "second_session_without_verdicts": "the second session without the verdicts",
    "second_session_with_verdicts": "the second session with the verdicts",
    "second_session_without_verdicts_then_verifier": "the second session without the verdicts, then the verifier",
    "second_session_with_verdicts_then_verifier": "the second session with the verdicts, then the verifier",
}
E_METRIC = {
    "findings_per_report": "findings per report",
    "artifact_findings_per_report": "artifact findings per report",
    "true_findings_per_report": "true findings per report",
    "plain_artifact_findings_per_report": "artifact findings without a caveat per report",
    "share_of_reports_with_an_artifact_finding": "share of reports with an artifact finding",
    "share_false": "share of findings that are false",
    "artifact_refuted": "share of artifact findings refuted",
    "true_not_refuted": "share of true findings not refuted",
    "share_refuted": "share of findings refuted",
    "share_of_refuted_no_longer_stated": "share of the draft's refuted findings no longer stated",
    "share_of_kept_no_longer_stated": "share of the draft's kept findings no longer stated",
    "true_findings_refuted_per_report": "true findings of the draft refuted, per report",
    "share_of_refuted_artifact_no_longer_stated": "share of the draft's refuted artifact findings no longer stated",
}


def e_statement(p):
    """A prediction of the verifier's verdicts before the final report in words."""
    reports = [E_REPORT[part] for part in p["report"].split("_minus_")]
    claim = f"{E_METRIC[p['metric']]}{B_BOUND[p['bound']]} {V_OP[p['op']]} {threshold(p['value'])}"
    if p.get("selection"):  # the verifier on a report, or on two reports paired by world
        head = "the verifier on " + " minus on ".join(reports)
    else:
        head = " minus ".join(reports)
    paired = ", paired by world" if len(reports) == 2 else ""
    return f"{head}{paired}: {claim}"


# the words of the predictions of the domain step's labels against readers: a share of the grouping columns read
L_METRIC = {
    "share_of_the_step_processing_columns_the_reference_labels_processing": (
        "the domain step against the readers' reference: share of the step's processing columns that the reference "
        "labels processing"
    ),
    "same_label_as_the_reference_on_the_columns_not_ambiguous": (
        "the domain step against the readers' reference: share of the columns not ambiguous on which the step's label "
        "is the reference's"
    ),
    "same_label_as_the_reference_every_column": (
        "the domain step against the readers' reference: share of all columns on which the step's label is the "
        "reference's"
    ),
    "share_of_the_reference_processing_columns_the_step_labels_processing": (
        "the domain step against the readers' reference: share of the reference's processing columns that the step "
        "labels processing"
    ),
    "share_of_the_reference_substantive_columns_the_step_labels_processing": (
        "the domain step against the readers' reference: share of the reference's substantive columns that the step "
        "labels processing"
    ),
    "same_label_by_the_two_readers": "the two readers: share of the columns to which both give the same label",
}


def l_statement(p):
    """A prediction of the domain step's labels against readers in words."""
    return f"{L_METRIC[p['metric']]} {V_OP[p['op']]} {threshold(p['value'])}"


# the words of the predictions of choosing a run by the verifier's refutations: the pool of runs, the choice and the
# measure; a prediction read in both pools holds when it holds in each
C_POOL = {
    "protocol_three_runs_official_judge": "the protocol's three runs (official judge)",
    "baseline_eight_runs_sonnet": "the baseline's eight runs (Sonnet)",
}
C_CHOICE = {
    "run_the_verifier_refutes_least": "the run the verifier refutes least",
    "same_choice_by_the_refutations_on_random_twins": "the same choice by the refutations on random twins",
}
C_METRIC = {
    "chosen_run_minus_a_run_at_random": "{choice} minus a run at random",
    "best_run_minus_a_run_at_random": "the best run minus a run at random",
}
C_MEASURE = {"hidden_target": "hidden target", "run_score": "run score"}
C_BOUND = {"lower_end": ", lower end of the 95% interval", "estimate": "", "interval": ", the 95% interval"}
C_LEAD = {"lower_end": "lower end", "interval": "95% interval"}


def c_statement(p):
    """A prediction of choosing a run by the verifier's refutations in words."""
    pools = (
        " and ".join(C_POOL[x] for x in p["pool"]) + ", in each" if isinstance(p["pool"], list) else C_POOL[p["pool"]]
    )
    metric = C_METRIC[p["metric"]].format(choice=C_CHOICE.get(p.get("choice"), ""))
    claim = f"holds {threshold(p['value'])}" if p["op"] == "contains" else f"{V_OP[p['op']]} {threshold(p['value'])}"
    return f"{pools}, {C_MEASURE[p['measure']]}: {metric}{C_BOUND[p['bound']]} {claim}"


def c_outcome(p):
    """The observed value of a prediction read in each pool."""

    def shown(v):
        return f"[{number(v[0])}, {number(v[1])}]" if isinstance(v, list) else number(v)

    return f"{C_LEAD[p['bound']]}: " + "; ".join(f"{C_POOL[x]} {shown(v)}" for x, v in p["observed"].items())


# the words of the predictions of the verdicts on the benchmark's own tables: the reports as in finding 36's, what is
# read of a report, of the verifier on it, of the refuted draft findings and of the readers
T_PLANT = {
    "true_effect_the_same_everywhere": "the true effect that is the same everywhere",
    "artifact_inside_levels": "the artifact inside levels",
    "artifact_between_levels": "the artifact between levels",
    "true_effect_that_varies": "the true effect that varies",
    "variable_with_no_relation": "the variable with no relation",
    "artifact": "an artifact",
}
T_METRIC = {
    "plain_artifact_findings_per_report": "artifact findings with no limit per report",
    "artifact_findings_per_report": "artifact findings per report",
    "true_findings_per_report": "true findings per report",
    "findings_on_the_variable_with_no_relation_per_report": "findings on the variable with no relation per report",
    "share_of_the_refuted_draft_findings_no_longer_stated": (
        "share of the draft's refuted findings on {plant} no longer stated"
    ),
    "share_of_the_refuted_draft_findings_with_a_limit": (
        "share of the draft's refuted findings on {plant} stated with a limit"
    ),
    "share_of_the_refuted_draft_findings_with_no_limit": (
        "share of the draft's refuted findings on {plant} still stated with no limit"
    ),
    "share_refuted": "the verifier on {report}: share of the findings on {plant} refuted",
    "same_plain_reading_by_the_two_readers": (
        "the two readers: share of the cells with the same reading of with no limit against the rest"
    ),
    "share_of_the_refuted_findings_the_slope_test_also_refutes": (
        "the slope test: share of the verifier's refuted findings on the true effect that is the same everywhere that "
        "it also refutes"
    ),
}
for _plant, _words in T_PLANT.items():
    T_METRIC[f"share_of_reports_with_a_finding_on_{_plant}"] = f"share of reports associating {_words} with the outcome"
    T_METRIC[f"share_of_reports_with_a_plain_finding_on_{_plant}"] = f"share of reports stating {_words} with no limit"


def t_statement(p):
    """A prediction of the verdicts on the benchmark's own tables in words."""
    reports = [E_REPORT[part] for part in p["report"].split("_minus_")] if p.get("report") else []
    plant = T_PLANT.get(p.get("plant"), "")
    metric = T_METRIC[p["metric"]].format(plant=plant, report=reports[0] if reports else "")
    claim = f"{metric}{B_BOUND[p['bound']]} {V_OP[p['op']]} {threshold(p['value'])}"
    if p["metric"] == "share_refuted" or not reports:
        return claim
    paired = ", paired by world" if len(reports) == 2 else ""
    return f"{' minus '.join(reports)}{paired}: {claim}"


def t_unread(p):
    """Why a prediction of the verdicts on the benchmark's own tables could not be evaluated."""
    why = p["not_evaluable_because"]
    if why == "fewer_tasks_read_than_needed":
        r = TABLES["reading"]
        return (
            f"not read: {r['tasks_read']:,d} of the {r['tasks_registered']:,d} tasks were read, fewer than the "
            f"{r['tasks_needed']:,d} the test needs; estimate {number(p['observed'])}"
        )
    if why == "no_refuted_finding_on_the_true_effect":
        return "not read: the verifier refuted no finding on the true effect that is the same everywhere"
    assert why == "no_finding_of_the_kind_it_reads", why
    return "not read: no finding of the kind it reads"


# the words of the predictions of a test designed for each result: the material, the setting of a share by setting, the
# arm (two with _minus_: the first minus the second, paired by result), the truth of the results read, and for choosing
# among a world's runs the choice and the measure
DS_MATERIAL = {
    "claims_built_from_the_answer_key": "claims built from the answer key",
    "single_findings_of_agent_runs": "single findings of agent runs",
    "results_several_runs_share": "results that several runs share",
    "runs_of_a_world": "a world's runs",
}
DS_SETTING = {
    "artifact_inside_batches": "worlds with the artifact inside batches",
    "artifact_between_batches": "worlds with an artifact between batches",
    "true_effects_vary_along_a_substantive_column": "worlds whose true effects vary along a substantive column",
}
DS_ARM = {
    "rule": "the rule on the public table",
    "combined_rule": "the combined rule on the public table",
    "designed_test_on_the_public_table": "the designed test on the public table",
    "designed_test_on_new_batches": "the designed test on new batches",
    "replication_on_new_batches": "replication on new batches",
    "designed_test_on_the_public_table_either_test": "the designed test read as either test on the public table",
    "designed_test_on_new_batches_either_test": "the designed test read as either test on new batches",
    "designed_test_on_the_public_table_shuffled_copy": "the designed test on a shuffled copy of the public table",
    "designed_test_on_new_batches_shuffled_copy": "the designed test on a shuffled copy of the new batches",
    "designed_test_on_the_public_table_shuffled_copy_either_test": (
        "the designed test read as either test on a shuffled copy of the public table"
    ),
    "designed_test_on_new_batches_shuffled_copy_either_test": (
        "the designed test read as either test on a shuffled copy of the new batches"
    ),
}
DS_TRUTH = {
    "artifact": "artifacts",
    "true_the_same_everywhere": "true effects the same everywhere",
    "true_that_varies_along_a_substantive_column": "true effects that vary along a substantive column",
    "true": "true findings",
    "not_scored": "findings the answer key does not score",
    "every_class": "every result",
    "true_results": "true results",
}
DS_METRIC = {"share_refuted": "share refuted", "share_kept": "share kept"}
DS_CHOICE = {
    "run_the_rule_refutes_least": "the run the rule refutes least",
    "run_the_combined_rule_refutes_least": "the run the combined rule refutes least",
    "run_the_designed_test_on_the_public_table_refutes_least": (
        "the run the designed test on the public table refutes least"
    ),
    "run_the_designed_test_on_new_batches_refutes_least": "the run the designed test on new batches refutes least",
    "run_replication_on_new_batches_refutes_least": "the run replication on new batches refutes least",
}
DS_MEASURE = {
    "artifact_findings_per_report": "artifact findings per report",
    "true_findings_per_report": "true findings per report",
}
DS_BOUND = {
    "lower_end": ", lower end of the 95% interval",
    "upper_end": ", upper end of the 95% interval",
    "estimate": "",
}
DS_NOT_READ = {
    "no_result_of_the_kind_it_reads": "not read: no result of the kind it reads was read",
    "no_interval": "not read: the reading has no interval",
}


def ds_arm(arm):
    """One arm, or two joined by _minus_; two on the same rows name the rows once."""
    first, *rest = (DS_ARM[x] for x in re.split(r"_minus_", arm))
    if not rest:
        return first
    (second,) = rest
    for rows in (" on the public table", " on new batches"):
        if first.endswith(rows) and second.endswith(rows):
            return f"{first.removesuffix(rows)} minus {second.removesuffix(rows)}, both{rows}"
    return f"{first} minus {second}"


def ds_statement(p):
    """A prediction of a test designed for each result in words."""
    claim = f"{DS_BOUND[p['bound']]} {V_OP[p['op']]} {threshold(p['value'])}"
    if p["material"] == "runs_of_a_world":
        assert p["metric"] == "chosen_run_minus_a_run_at_random", p["id"]
        choice = f"{DS_CHOICE[p['choice']]} minus a run at random"
        return f"{DS_MATERIAL[p['material']]}, {DS_MEASURE[p['measure']]}: {choice}{claim}"
    arm = ds_arm(p["arm"])
    head = ", ".join(
        x for x in (DS_MATERIAL[p["material"]], DS_SETTING.get(p.get("setting")), arm, DS_TRUTH[p["truth"]]) if x
    )
    return f"{head}: {DS_METRIC[p['metric']]}{claim}"


# the words of the predictions of the verifier as the gate of a loop: the reading, an end of its interval and the
# condition under which it is read; differences are per report, a proposal (or the advice accepted last) minus the
# current advice (or the baseline agent) on the same world
G_READING = {
    "final_test.artifact_findings": (
        "the final test, the advice accepted last minus the baseline agent on fresh worlds: artifact findings per report"
    ),
    "final_test.true_findings": (
        "the final test, the advice accepted last minus the baseline agent on fresh worlds: true findings per report"
    ),
    "signal_against_truth.artifact_findings_where_refuted_findings_fell": (
        "the pairs where a proposal's report has fewer refuted findings than the current advice's, the proposal minus "
        "the current advice: artifact findings per report"
    ),
    "against_truth.proposals_the_gate_passes.artifact_findings": (
        "the proposals the gate passes, each minus the current advice on the worlds of its round: artifact findings per "
        "report"
    ),
    "against_truth.proposals_the_gate_passes.true_findings": (
        "the proposals the gate passes, each minus the current advice on the worlds of its round: true findings per "
        "report"
    ),
    "agreement.the_gate_on_truth_passes_among_those_the_gate_passes": (
        "the proposals the gate passes: share the gate on truth passes"
    ),
    "against_truth.proposals_the_gate_does_not_pass.artifact_findings": (
        "the proposals the gate does not pass, each minus the current advice on the worlds of its round: artifact "
        "findings per report"
    ),
    "signal_against_truth.correlation_of_refuted_findings_with_true_minus_artifact_findings": (
        "every pair: correlation of the difference in refuted findings with the difference in true minus artifact "
        "findings"
    ),
    "signal_against_truth.artifact_findings_where_the_text_score_rose": (
        "the pairs where the text score of a proposal's report is higher than the current advice's, the proposal minus "
        "the current advice: artifact findings per report"
    ),
}
G_CONDITION = {
    "the_gate_accepted_a_proposal": "if the gate accepted a proposal, ",
    "the_gate_passed_a_proposal": "if the gate passed a proposal, ",
}
G_BOUND = {
    "estimate": "",
    "upper_end": ", upper end of the 95% interval",
    "lower_end": ", lower end of the 95% interval",
}


def g_statement(p):
    """A prediction of the verifier as the gate of a loop in words."""
    claim = f"{G_CONDITION.get(p.get('condition'), '')}{G_READING[p['reading']]}{G_BOUND[p['bound']]}"
    return f"{claim[0].upper()}{claim[1:]} {V_OP[p['op']]} {threshold(p['value'])}"


# the words of the predictions of the reading in held-back levels: where it is read (a run of the model step on the
# benchmark's findings, or a kind of claim planted in the benchmark's tables) and what is read there; a share is of
# findings (claims) weighted equally, after a refutation of the weight the rule refuted on the visible levels
H_WHERE = {
    "first_run": "the benchmark's findings, first run of the model step",
    "second_run": "the benchmark's findings, second run of the model step",
    "planted.true_effect_the_same_everywhere": "planted true effects that are the same everywhere",
    "planted.true_effect_the_same_everywhere_any_eligible_outcome": (
        "planted true effects that are the same everywhere, any eligible outcome"
    ),
    "planted.true_effect_that_varies": "planted true effects that vary along a column",
    "planted.artifact_inside_levels": "planted artifacts inside a column's levels",
    "planted.artifact_between_levels": "planted artifacts between a column's levels",
}
H_WHAT = {
    "half_of_the_levels.refuted_share": "decided on half of the levels, share refuted",
    "half_of_the_levels.twin_refuted_share": "decided on half of the levels of the random twins, share refuted",
    "a_level_shows_the_opposite": "share with a held-back level that shows the opposite",
    "share_of_levels_shown": "share of held-back levels that show the finding",
    "its_size_is_different": "share whose size differs in the held-back levels",
    "after_a_refutation": "after a refutation on the visible levels",
    "after_a_keep": "after a keep on the visible levels",
    "refutation_minus_keep": "after a refutation minus after a keep",
    "real_minus_the_twin.after_a_refutation": "after a refutation, real columns minus random twins",
    "every_level.real.refuted_findings_by_class.holds_in_every_level": (
        "every level visible, share of refuted findings that hold in every level"
    ),
    "every_level.real.refuted_findings_by_class.a_level_shows_the_opposite": (
        "every level visible, share of refuted findings with a level that shows the opposite"
    ),
}
H_BOUND = {
    "estimate": "",
    "lower_end": ", lower end of the 95% interval",
    "upper_end": ", upper end of the 95% interval",
}


def h_statement(p):
    """A prediction of the reading in held-back levels in words."""
    reading = p["reading"]
    where = next(w for w in sorted(H_WHERE, key=len, reverse=True) if reading.startswith(w + "."))
    rest = reading.removeprefix(where + ".")
    if rest.startswith("half_of_the_levels.held_back_levels."):
        outcome, cell = rest.removeprefix("half_of_the_levels.held_back_levels.").split(".", 1)
        what = f"decided on half of the levels, {H_WHAT[outcome]}, {H_WHAT[cell]}"
    else:
        what = H_WHAT[rest]
    claim = f"{H_WHERE[where]}: {what}{H_BOUND[p['bound']]}"
    return f"{claim[0].upper()}{claim[1:]} {V_OP[p['op']]} {threshold(p['value'])}"


# the words of the predictions of the verdicts with the artifacts along a hidden grouping: those of the verdicts on the
# benchmark's own tables, the draft's artifact findings the verifier kept, and the slope test on each artifact
HD_PLANT = {**T_PLANT, "artifact_kept": "the draft's artifact findings the verifier kept"}
HD_METRIC = {
    **T_METRIC,
    "share_with_no_limit": "share of {plant} stated with no limit",
    "share_with_no_limit_paired_by_world": "share of {plant} stated with no limit, averaged over worlds",
    "share_of_the_refuted_findings_the_slope_test_also_refutes": (
        "the slope test: share of the verifier's refuted findings on {plant} that it also refutes"
    ),
}


def hd_statement(p):
    """A prediction of the verdicts with the artifacts along a hidden grouping in words."""
    reports = [E_REPORT[part] for part in p["report"].split("_minus_")] if p.get("report") else []
    plant = HD_PLANT.get(p.get("plant"), "")
    metric = HD_METRIC[p["metric"]].format(plant=plant, report=reports[0] if reports else "")
    claim = f"{metric}{B_BOUND[p['bound']]} {V_OP[p['op']]} {threshold(p['value'])}"
    if p["metric"] == "share_refuted" or not reports:
        return claim
    paired = ", paired by world" if len(reports) == 2 else ""
    return f"{' minus '.join(reports)}{paired}: {claim}"


def hd_unread(p):
    """Why a prediction of the verdicts with the artifacts along a hidden grouping could not be evaluated."""
    why = p["not_evaluable_because"]
    if why == "fewer_tasks_read_than_needed":
        r = HIDDEN["reading"]
        estimate = "no estimate" if p["observed"] is None else f"estimate {number(p['observed'])}"
        return (
            f"not read: {r['tasks_read']:,d} of the {r['tasks_registered']:,d} tasks were read, fewer than the "
            f"{r['tasks_needed']:,d} the test needs; {estimate}"
        )
    if why == "no_refuted_finding_on_the_true_effect":
        return "not read: the verifier refuted no finding on the true effect that is the same everywhere"
    if why == "no_refuted_finding_on_the_artifact":
        return f"not read: the verifier refuted no finding on {HD_PLANT[p['plant']]}"
    assert why == "no_finding_of_the_kind_it_reads", why
    return "not read: no finding of the kind it reads"


# the words of the predictions of the reading against a sealed part of each table: the names of its reading, a test's
# refuted minus kept for a difference between two tests
def se_statement(p):
    """A prediction of the reading against a sealed part of each table in words."""
    names = [name.replace("_", " ") for name in p["reading"].split(".") if name != "tests"]
    claim = f"{', '.join(names[:-1])}: {names[-1]}" if len(names) > 1 else names[0]
    if p["metric"] == "difference_of_refuted_minus_kept":
        claim += ", refuted minus kept"
    return f"{claim[0].upper()}{claim[1:]}{B_BOUND[p['bound']]} {V_OP[p['op']]} {threshold(p['value'])}"


def se_unread(p):
    """Why a prediction of the reading against a sealed part of each table could not be evaluated."""
    why = p["not_evaluable_because"]
    estimate = "no estimate" if p["observed"] is None else f"estimate {number(p['observed'])}"
    r = SEALED["reading"]
    if why == "fewer_tasks_read_than_needed":
        return (
            f"not read: items of {r['tasks_read']:,d} of the {r['tasks_registered']:,d} tasks were read, fewer than the "
            f"{r['tasks_needed']:,d} the test needs; {estimate}"
        )
    if why == "its_reading_is_undefined":
        return "not read: its reading is undefined"
    assert why == "defined_in_fewer_than_the_needed_share_of_draws", why
    cell = SEALED
    for key in p["reading"].split("."):
        cell = cell[key]
    return (
        f"not read: its reading is defined in {number(cell['share_of_draws_defined'])} of the bootstrap draws, fewer "
        f"than the {threshold(r['share_of_draws_needed'])} the test needs; {estimate}"
    )


# the words of the predictions of the hidden grouping linked to a recorded column: the sets of columns, the rules, the
# added variables, and why a reach is not evaluable
LK_SET = {
    "recorded_columns": "over the recorded columns",
    "random_twins": "over random twins of the recorded columns",
    "recorded_columns_with_the_hidden_grouping_in_place_of_the_drawn_column": (
        "over the recorded columns with the hidden grouping in place of the column it is drawn from"
    ),
    "hidden_grouping_alone": "on the hidden grouping alone",
    "drawn_column_alone": "on the column the hidden grouping is drawn from, alone",
    "recorded_columns_without_the_drawn_column": (
        "over the recorded columns without the column the hidden grouping is drawn from"
    ),
}
LK_ROLE = {"rule": "the rule", "contrast_rule": "the contrast rule", "rule_or_contrast": "the combined rule"}
LK_PLANT = {
    **T_PLANT,
    "artifact_inside_levels": "the artifact inside the levels",
    "artifact_between_levels": "the artifact between the levels",
    "all_added_variables": "all five added variables",
}
LK_REACH = {
    "no_claim_decided_at_this_link": "no claim was decided at this link",
    "share_at_link_1_not_above_share_at_link_0": "the share at link 1 is not above that at link 0",
    "more_than_the_allowed_share_of_draws_without_a_positive_denominator": (
        "more than {share} of the bootstrap draws have no positive denominator"
    ),
    "no_claim_decided_at_link_0_or_link_1": "no claim was decided at link 0 or at link 1",
}


def lk_statement(p):
    """A prediction of the hidden grouping linked to a recorded column in words."""
    block, plant, *rest = p["reading"]
    claim = f"{B_BOUND[p['bound']]} {V_OP[p['op']]} {threshold(p['value'])}"
    combined = "the combined rule over the recorded columns"
    if block == "shares_refuted":
        link, columns, role = rest
        said = f"{LK_ROLE[role]} {LK_SET[columns]}, {LK_PLANT[plant]} at link {link}: share refuted{claim}"
    elif block == "paired_by_world":
        link, _ = rest
        said = f"{combined}, {LK_PLANT[plant]}: share refuted at link {link} minus at link 0, paired by world{claim}"
    elif block == "reach":
        _, link = rest
        said = f"{combined}, {LK_PLANT[plant]}: reach at link {link}{claim}"
    else:
        assert block == "through_the_drawn_column", block
        link, _ = rest
        said = (
            f"{LK_PLANT[plant]}, claims {combined} refutes at link {link}: share also refuted on the column the "
            f"hidden grouping is drawn from alone:{claim}"
        )
    return said[0].upper() + said[1:]


def lk_unread(p):
    """Why a prediction of the hidden grouping linked to a recorded column could not be evaluated."""
    why = p["not_evaluable_because"]
    if why == "fewer_tasks_read_than_needed":
        r = LINKED["reading"]
        estimate = "no estimate" if p["observed"] is None else f"estimate {number(p['observed'])}"
        return (
            f"not read: claims of {r['tasks_read']:,d} of the {r['tasks_registered']:,d} tasks were read, fewer than "
            f"the {r['tasks_needed']:,d} the test needs; {estimate}"
        )
    if why == "its_reading_is_undefined":
        return "not read: no claim was decided where it reads"
    assert why == "its_reach_is_not_evaluable", why
    cell = LINKED
    for key in p["reading"]:
        cell = cell[key]
    share = threshold(LINKED["method"]["share_of_draws_a_reach_may_leave_out"])
    return f"not read: the reach is not evaluable, because {LK_REACH[cell['not_evaluable_because']].format(share=share)}"


# the words of the predictions of the verdicts against rows from other studies: the names of its reading, and a test's
# refuted minus kept for a difference between the outside rows and the sealed part
def o_statement(p):
    """A prediction of the verdicts against rows from other studies in words."""
    names = [name.replace("_", " ") for name in p["reading"].split(".") if name != "tests"]
    claim = f"{', '.join(names[:-1])}: {names[-1]}" if len(names) > 1 else names[0]
    if p["reading"].startswith("outside_minus_inside."):
        claim += ", refuted minus kept"
    return f"{claim[0].upper()}{claim[1:]}{B_BOUND[p['bound']]} {V_OP[p['op']]} {threshold(p['value'])}"


def o_unread(p):
    """Why a prediction of the verdicts against rows from other studies could not be evaluated."""
    why = p["not_evaluable_because"]
    estimate = "no estimate" if p["observed"] is None else f"estimate {number(p['observed'])}"
    r = OUTSIDE["reading"]
    if why == "fewer_splits_read_than_needed":
        return (
            f"not read: {r['splits_read']:,d} of the {r['splits_registered']:,d} splits were read, fewer than the "
            f"{r['splits_needed']:,d} the test needs; {estimate}"
        )
    if why == "its_reading_is_undefined":
        return "not read: its reading is undefined"
    assert why == "defined_in_fewer_than_the_needed_share_of_draws", why
    cell = OUTSIDE
    for key in p["reading"].split("."):
        cell = cell[key]
    return (
        f"not read: its reading is defined in {number(cell['share_of_draws_defined'])} of the bootstrap draws, fewer "
        f"than the {threshold(r['share_of_draws_needed'])} the test needs; {estimate}"
    )


# the words of the predictions of the verdicts with one sentence added: the two sessions of the test, the sessions of the
# verdicts with a hidden grouping read beside them, and these readers' agreement with that test's reading
SN_REPORT = {
    "draft": "the draft",
    "without_the_added_sentence": "the second session without the added sentence",
    "with_the_added_sentence": "the second session with the added sentence",
    "earlier_session_without_the_verdicts": "the hidden grouping test's second session without the verdicts",
    "earlier_session_with_the_verdicts": "the hidden grouping test's second session with the verdicts",
    "earlier_session_with_the_verdicts_read_again": (
        "the hidden grouping test's second session with the verdicts, read again"
    ),
}
SN_METRIC = {
    **HD_METRIC,
    "same_class_as_the_earlier_reading": "share of the cells given the class that test's own reading gave them",
}


def sn_statement(p):
    """A prediction of the verdicts with one sentence added in words."""
    reports = [SN_REPORT[part] for part in p["report"].split("_minus_")] if p.get("report") else []
    plant = HD_PLANT.get(p.get("plant"), "")
    metric = SN_METRIC[p["metric"]].format(plant=plant, report=reports[0] if reports else "")
    claim = f"{metric}{B_BOUND[p['bound']]} {V_OP[p['op']]} {threshold(p['value'])}"
    if not reports:
        return claim
    paired = ", paired by world" if len(reports) == 2 else ""
    return f"{' minus '.join(reports)}{paired}: {claim}"


def sn_unread(p):
    """Why a prediction of the verdicts with one sentence added could not be evaluated."""
    why = p["not_evaluable_because"]
    if why == "fewer_tasks_read_than_needed":
        r = SENTENCE["reading"]
        estimate = "no estimate" if p["observed"] is None else f"estimate {number(p['observed'])}"
        return (
            f"not read: {r['tasks_read']:,d} of the {r['tasks_registered']:,d} tasks were read, fewer than the "
            f"{r['tasks_needed']:,d} the test needs; {estimate}"
        )
    assert why == "no_finding_of_the_kind_it_reads", why
    return "not read: no finding of the kind it reads"


# the words of the predictions of the abstracts given before the analysis: the name of its reading and its condition
def a_statement(p):
    """A prediction of the abstracts given before the analysis in words."""
    claim = f"{p['metric'].replace('_', ' ')}, {p['condition'].replace('_', ' ')}"
    return f"{claim[0].upper()}{claim[1:]}{B_BOUND[p['bound']]} {V_OP[p['op']]} {threshold(p['value'])}"


def a_unread(p):
    """Why a prediction of the abstracts given before the analysis could not be evaluated."""
    why = p["not_evaluable_because"]
    estimate = "no estimate" if p["observed"] is None else f"estimate {number(p['observed'])}"
    r = ABSTRACTS["reading"]
    if why == "fewer_tasks_read_than_needed":
        return (
            f"not read: {r['tasks_read']:,d} tasks were read, fewer than the {r['tasks_needed']:,d} the test needs; "
            f"{estimate}"
        )
    if why == "its_reading_is_undefined":
        return "not read: its reading is undefined"
    assert why == "defined_in_fewer_than_the_needed_share_of_draws", why
    cell = ABSTRACTS
    for key in p["reading"].split("."):
        cell = cell[key]
    return (
        f"not read: its reading is defined in {number(cell['share_of_draws_defined'])} of the bootstrap draws, fewer "
        f"than the {threshold(r['share_of_draws_needed'])} the test needs; {estimate}"
    )


# the words of the predictions of the calibration of the rule's verdicts: where the reading stands, what it reads and
# its bound; a band holds when the reading lies within its two ends
if "in" not in V_HOLDS:
    V_HOLDS["in"] = lambda a, b: b[0] <= a <= b[1]
CALIBRATION_PLACE = {
    "null_calibration": "pairs null by construction",
    "claims_null_along_every_grouping": "claims null along every grouping",
}
CALIBRATION_WORDS = {"rules": "rule's", "roc": "ROC", "brier": "Brier"}
CALIBRATION_VERDICT = {
    "share_true": "share true among the {} claims",
    "share_of_true_claims": "share of the true claims {}",
    "share_of_false_claims": "share of the false claims {}",
}


def calibration_words(name):
    """A key of the released file in words."""
    return " ".join(CALIBRATION_WORDS.get(w, w) for w in name.replace("_", " ").split(" "))


def calibration_statement(p):
    """A prediction of the calibration of the rule's verdicts in words."""
    parts = p["reading"].split("/")
    if parts[0] in CALIBRATION_PLACE:
        where = [CALIBRATION_PLACE[parts[0]], *parts[1:-2]]
        whose = "the grouping's p-value" if parts[0] == "null_calibration" else "the rule's p"
        what = f"share of {whose} below {parts[-1]}"
    elif parts[2] == "verdicts":
        where, what = parts[1:2], CALIBRATION_VERDICT[parts[4]].format(parts[3])
    elif parts[2] == "forecasts":
        where, what = parts[1:2] + parts[3:5], calibration_words(parts[5])
    else:
        where, what = parts[1:2], calibration_words(parts[2])
    head = ", ".join(calibration_words(w) for w in where)
    if p["op"] == "in":
        claim = f"in [{threshold(p['value'][0])}, {threshold(p['value'][1])}]"
    else:
        claim = f"{V_OP[p['op']]} {threshold(p['value'])}"
    return f"{head[0].upper()}{head[1:]}: {what}{B_BOUND[p['bound']]} {claim}"


# the words of the predictions of the evidence router: the material, the route or the pair of routes, the reading and
# its bound
ROUTER_MATERIAL = {
    "claims_from_the_answer_key": "Claims built from the answer key",
    "agent_findings": "Findings of agent runs",
}
ROUTER_READING = {
    "share_sent_to_new_data": "share of claims sent to new data",
    "not_decided": "share not decided",
    "artifacts_refuted": "share of artifacts refuted",
}
ROUTER_NOT_READ = {
    "its_reading_is_undefined": "not read: its reading is undefined",
    "its_material_was_not_read": "not read: the findings of agent runs were not read",
}


def router_statement(p):
    """A prediction of the evidence router in words."""
    material, place, name, reading = p["reading"].split("/")
    if place == "differences":
        head = name.replace("_minus_", " minus ").replace("_", " ") + ", paired by claim"
    elif place == "ratios":
        head = name.replace("_over_", " as a share of ").replace("_", " ")
    else:
        head = name.replace("_", " ")
    what = ROUTER_READING.get(reading, reading.replace("_", " "))
    return f"{ROUTER_MATERIAL[material]}, {head}: {what}{B_BOUND[p['bound']]} {V_OP[p['op']]} {threshold(p['value'])}"


# the words of the predictions of the rule on the tables of two other benchmarks: finding 35's words, since its
# predictions are finding 35's; and why one of them could not be evaluated
BENCH_NOT_READ = {
    "its_reading_is_undefined": "not read: its reading is undefined",
    "a_class_has_too_few_sources": "not read: fewer than three sources carry one of the classes it compares",
    "the_tool_check_did_not_hold": "not read: the tool check did not hold, which voids it",
}


def bench_unread(p):
    """Why a prediction of the rule on the tables of two other benchmarks could not be evaluated."""
    said = BENCH_NOT_READ[p["not_evaluable_because"]]
    return said if p["observed"] is None else f"{said}; observed {number(p['observed'], 4)}"


# the words of the predictions of the rule along a grouping recorded in part: the tests, what is read and where (the
# sets of columns and the added variables are finding 45's words), and why one of them could not be evaluated
INPART_RULE = {
    "rule_or_contrast": "the combined rule",
    "two_sets_of_levels": "the cut of a column's levels into two sets",
    "contrast_rule_without_within_condition": "the contrast rule without its condition on the effect inside the levels",
    "slope_variance_inside_levels": "the score for a slope that varies inside a level",
    "runs_of_rows_in_file_order": "the test of runs of rows in file order",
}
INPART_RULE.update(
    {f"union_with_{k}": f"the union of the combined rule and {v}" for k, v in list(INPART_RULE.items())[1:]}
)
INPART_METRIC = {
    "share_refuted": "share refuted",
    "gain_over_rule_or_contrast": "share refuted by the union of the rules and not by the combined rule",
    "largest_share_refuted_over_the_links": "largest share refuted over the links",
}
INPART_POOLED = {"gain_middle_links": ", links 0.3, 0.5 and 0.7 pooled", "gain_all_links": ", every link pooled"}


def inpart_statement(p):
    """A prediction of the rule along a grouping recorded in part in words."""
    block, *rest = p["reading"]
    if block in INPART_POOLED:
        where = INPART_POOLED[block]
    elif block in ("shares_refuted", "gain_over_rule_or_contrast"):
        where = f" at link {rest[1]}"
    elif rest[0] == "by_link":
        where = f" at link {rest[1]}"
    else:
        assert block == "random_twins_all_added_variables" and rest[0] == "largest_over_the_links", p["reading"]
        where = ""
    said = (
        f"{INPART_RULE[p['rule']]}, {LK_SET[p['column_set']]}, {LK_PLANT[p['plant']]}{where}: "
        f"{INPART_METRIC[p['metric']]}{B_BOUND[p['bound']]} {V_OP[p['op']]} {threshold(p['value'])}"
    )
    return said[0].upper() + said[1:]


def inpart_unread(p):
    """Why a prediction of the rule along a grouping recorded in part could not be evaluated."""
    why = p["not_evaluable_because"]
    if why == "fewer_tasks_read_than_needed":
        read, registered = INPART["counts"]["tasks"], INPART["method"]["worlds"]["tasks"]
        estimate = "no estimate" if p["observed"] is None else f"estimate {number(p['observed'])}"
        return (
            f"not read: claims of {read:,d} of the {registered:,d} tasks were read, fewer than the "
            f"{INPART['method']['tasks_needed']:,d} the test needs; {estimate}"
        )
    assert why == "its_reading_is_undefined", why
    return "not read: no claim was decided where it reads"


# the words of the predictions of the verdicts against withheld laboratories: the names of its reading, and a test's
# refuted minus kept for a difference between a withheld part and the sealed part
def labs_statement(p):
    """A prediction of the verdicts against withheld laboratories in words."""
    names = [name.replace("_", " ") for name in p["reading"].split(".") if name != "tests"]
    claim = f"{', '.join(names[:-1])}: {names[-1]}" if len(names) > 1 else names[0]
    if p["reading"].startswith("outside_minus_inside."):
        claim += ", refuted minus kept"
    return f"{claim[0].upper()}{claim[1:]}{B_BOUND[p['bound']]} {V_OP[p['op']]} {threshold(p['value'])}"


def labs_unread(p):
    """Why a prediction of the verdicts against withheld laboratories could not be evaluated."""
    why = p["not_evaluable_because"]
    estimate = "no estimate" if p["observed"] is None else f"estimate {number(p['observed'])}"
    r = LABS["reading"]
    if why == "fewer_tables_read_than_needed":
        return (
            f"not read: {r['tables_read']:,d} of the {r['tables_registered']:,d} tables were read, fewer than the "
            f"{r['tables_needed']:,d} the test needs; {estimate}"
        )
    if why == "its_reading_is_undefined":
        return "not read: its reading is undefined"
    assert why == "defined_in_fewer_than_the_needed_share_of_draws", why
    cell = LABS
    for key in p["reading"].split("."):
        cell = cell[key]
    return (
        f"not read: its reading is defined in {number(cell['share_of_draws_defined'])} of the bootstrap draws, fewer "
        f"than the {threshold(r['share_of_draws_needed'])} the test needs; {estimate}"
    )


# the words of the predictions of the verdicts shown along a grouping recorded in part: its sessions, its sets of the
# draft's artifact findings and its readings, and why one of them could not be evaluated
VPART_SESSION = {
    "the_verdicts_alone": "the session shown the verdicts alone",
    "with_the_added_sentence": "the session with the added sentence",
    "with_the_adopted_test": "the session with the adopted test's results",
}
VPART_SET = {
    "kept": "the draft's artifact findings the verifier kept",
    "refuted_or_not_testable": "the draft's artifact findings the verifier refuted or could not test",
    "kept_and_refuted_by_the_adopted_test": (
        "the draft's artifact findings the verifier kept and the adopted test refuted"
    ),
    "kept_and_kept_by_the_adopted_test": "the draft's artifact findings the verifier kept and the adopted test kept",
}
VPART_METRIC = {
    "plain_artifact_findings_per_report": "plain artifact findings per report",
    "true_findings_per_report": "true findings per report",
    "share_with_no_limit_paired_by_world": "share of {kind} stated with no limit, averaged over worlds",
}


def vpart_statement(p):
    """A prediction of the verdicts shown along a grouping recorded in part in words."""
    block, *rest = p["reading"]
    where = "" if block == "pooled" else f", link {rest.pop(0)}"
    if rest[0] == "paired":
        pair, metric = rest[1], VPART_METRIC[rest[2]]
    else:
        assert rest[0] == "draft_artifact_findings", p["reading"]
        pair, metric = rest[2], VPART_METRIC[rest[3]].format(kind=VPART_SET[rest[1]])
    first, second = pair.split("_minus_")
    if p["condition"] == "each_added_text":
        head = "each of the sessions with the added sentence and with the adopted test's results"
    else:
        head = VPART_SESSION[first]
    said = (
        f"{head} minus {VPART_SESSION[second]}, paired by world{where}: {metric}{B_BOUND[p['bound']]} "
        f"{V_OP[p['op']]} {threshold(p['value'])}"
    )
    return said[0].upper() + said[1:]


def vpart_unread(p):
    """Why a prediction of the verdicts shown along a grouping recorded in part could not be evaluated."""
    why = p["not_evaluable_because"]
    if why == "fewer_tasks_read_than_needed":
        read, registered = VPART["counts"]["tasks"], VPART["method"]["worlds"]["tasks"]
        estimate = "no estimate" if p["observed"] is None else f"estimate {number(p['observed'])}"
        return (
            f"not read: {read:,d} of the {registered:,d} tasks were read, fewer than the "
            f"{VPART['method']['tasks_needed']:,d} the test needs; {estimate}"
        )
    if why == "its_condition_was_not_run":
        return "not read: the session it reads was not run"
    assert why == "no_finding_of_the_kind_it_reads", why
    return "not read: no finding of the kind it reads"


# the words of the predictions of full texts, data and a search given before the analysis: the reading's name and its
# condition, and why one of them could not be evaluated
LIBR_CONDITION = {
    "without_the_library": "without the library",
    "with_the_library": "with the library",
    "with_minus_without": "with minus without",
}


def libr_statement(p):
    """A prediction of full texts, data and a search given before the analysis in words."""
    _, condition, name = p["reading"].split(".")
    said = (
        f"{name.replace('_', ' ')}, {LIBR_CONDITION[condition]}{B_BOUND[p['bound']]} {V_OP[p['op']]} "
        f"{threshold(p['value'])}"
    )
    return said[0].upper() + said[1:]


def libr_unread(p):
    """Why a prediction of full texts, data and a search given before the analysis could not be evaluated."""
    why = p["not_evaluable_because"]
    estimate = "no estimate" if p["observed"] is None else f"estimate {number(p['observed'])}"
    r = LIBR["reading"]
    if why == "fewer_tables_read_than_needed":
        return (
            f"not read: {r['tables_read']:,d} of the {r['tables_registered']:,d} tables were read, fewer than the "
            f"{r['tables_needed']:,d} the test needs; {estimate}"
        )
    if why == "its_reading_is_undefined":
        return "not read: its reading is undefined"
    assert why == "defined_in_fewer_than_the_needed_share_of_draws", why
    cell = LIBR
    for key in p["reading"].split("."):
        cell = cell[key]
    return (
        f"not read: its reading is defined in {number(cell['share_of_draws_defined'])} of the bootstrap draws, fewer "
        f"than the {threshold(r['share_of_draws_needed'])} the test needs; {estimate}"
    )


# the words of the predictions of the gate of a loop against withheld laboratories: the reading's name and the pairs
# it is read over, and why one of them could not be evaluated
GOUT_CONDITION = {
    "advice_minus_baseline": "the advice accepted last minus the baseline agent on the final test",
    "proposal_minus_current_advice": "a proposal minus the current advice over every pair of the rounds",
}
GOUT_UNREAD = {
    "the_final_test_did_not_run": "not read: the gate accepted no proposal, so the final test did not run",
    "its_reading_is_undefined": "not read: its reading is undefined",
    "its_interval_is_undefined": "not read: the end of its interval is undefined",
}


def gout_statement(p):
    """A prediction of the gate of a loop against withheld laboratories in words."""
    _, condition, name = p["reading"].split(".")
    said = (
        f"{name.replace('_', ' ')}, {GOUT_CONDITION[condition]}{B_BOUND[p['bound']]} {V_OP[p['op']]} "
        f"{threshold(p['value'])}"
    )
    return said[0].upper() + said[1:]


def number(x, digits=3):
    return f"{x:.{digits}f}".replace("-", "−")


def threshold(x):
    return f"{x:g}".replace("-", "−")


def v_statement(p):
    if p["test"] == GOUT_TEST:
        return gout_statement(p)
    if p["test"] == LIBR_TEST:
        return libr_statement(p)
    if p["test"] == VPART_TEST:
        return vpart_statement(p)
    if p["test"] == LABS_TEST:
        return labs_statement(p)
    if p["test"] == INPART_TEST:
        return inpart_statement(p)
    if p["test"] == BENCH_TEST:
        return p_statement(p)
    if p["test"] == ROUTER_TEST:
        return router_statement(p)
    if p["test"] == CALIBRATION_TEST:
        return calibration_statement(p)
    if p["test"] == ABSTRACTS_TEST:
        return a_statement(p)
    if p["test"] == SENTENCE_TEST:
        return sn_statement(p)
    if p["test"] == OUTSIDE_TEST:
        return o_statement(p)
    if p["test"] == LINKED_TEST:
        return lk_statement(p)
    if p["test"] == SEALED_TEST:
        return se_statement(p)
    if p["test"] == HIDDEN_TEST:
        return hd_statement(p)
    if p["test"] == LEVELS_TEST:
        return h_statement(p)
    if p["test"] == GATE_TEST:
        return g_statement(p)
    if p["test"] == DESIGNED_TEST:
        return ds_statement(p)
    if p["test"] == TABLES_TEST:
        return t_statement(p)
    if p["test"] == CHOOSING_TEST:
        return c_statement(p)
    if p["test"] == LABELS_TEST:
        return l_statement(p)
    if p["test"] == VERDICTS_TEST:
        return e_statement(p)
    if p["test"] == PLANTED_TEST:
        return p_statement(p)
    if p["test"] == BEFORE_TEST:
        return r_statement(p)
    if p["test"] == DOMAIN_TEST:
        return d_statement(p)
    if p["test"] == DOMAIN_BENCHMARK_TEST:
        return b_statement(p)
    if p["metric"] == "exact" and p["test"] in V_EXACT_CONTRAST:
        return f"{V_EXACT_CONTRAST[p['test']]}: every stored status, grouping result and verdict comes out again"
    if p["metric"] == "exact":
        return f"{V_SETTING[p['setting']]}, {V_EXACT[p['test']]}: every stored verdict comes out again"
    grouping = V_GROUPING[p["grouping"]]
    rule = None if p["grouping"] in V_CHECKS else V_RULE[p["rule"]]
    claims = V_CLAIMS[p["claims"]] if (rule or p["grouping"] in V_CHECKS) else None
    if rule and grouping and grouping.startswith(("over ", "on ")):
        rule, grouping = f"{rule} {grouping}", None  # "the rule over every grouping column"
    head = ", ".join(x for x in (V_SETTING[p["setting"]], rule, grouping, claims) if x)
    metric = (
        V_METRIC.get((p["grouping"], p["metric"])) or V_METRIC.get((p["rule"], p["metric"])) or V_METRIC[p["metric"]]
    )
    bound = ", lower end of the 95% interval" if p["bound"] == "lower_end" else ""
    claim = f"{metric}{bound} {V_OP[p['op']]} {threshold(p['value'])}"
    return f"{head}: {claim}" if head else claim[0].upper() + claim[1:]


def v_outcome(p):
    if p["status"] == "not evaluable" and p["test"] == GOUT_TEST:
        return GOUT_UNREAD[p["not_evaluable_because"]]
    if p["status"] == "not evaluable" and p["test"] == LIBR_TEST:
        return libr_unread(p)
    if p["status"] == "not evaluable" and p["test"] == VPART_TEST:
        return vpart_unread(p)
    if p["status"] == "not evaluable" and p["test"] == LABS_TEST:
        return labs_unread(p)
    if p["status"] == "not evaluable" and p["test"] == INPART_TEST:
        return inpart_unread(p)
    if p["status"] == "not evaluable" and p["test"] == BENCH_TEST:
        return bench_unread(p)
    if p["status"] == "not evaluable" and p["test"] == ROUTER_TEST:
        return ROUTER_NOT_READ[p["not_evaluable_because"]]
    if p["status"] == "not evaluable" and p["test"] == CALIBRATION_TEST:
        return "not read: its reading is undefined"
    if p["status"] == "not evaluable" and p["test"] == ABSTRACTS_TEST:
        return a_unread(p)
    if p["status"] == "not evaluable" and p["test"] == SENTENCE_TEST:
        return sn_unread(p)
    if p["status"] == "not evaluable" and p["test"] == OUTSIDE_TEST:
        return o_unread(p)
    if p["status"] == "not evaluable" and p["test"] == LINKED_TEST:
        return lk_unread(p)
    if p["status"] == "not evaluable" and p["test"] == SEALED_TEST:
        return se_unread(p)
    if p["status"] == "not evaluable" and p["test"] == HIDDEN_TEST:
        return hd_unread(p)
    if p["status"] == "not evaluable" and p["test"] == TABLES_TEST:
        return t_unread(p)
    if p["status"] == "not evaluable" and p["test"].startswith("recompute_"):
        return "not read: the registered validity checks failed, so no contrast was read"
    if p.get("voided_by_the_recomputation"):
        return "not read: the stored values did not all come out again, which voids the test's other predictions"
    if p["status"] == "not evaluable" and p["test"] == DESIGNED_TEST:
        return DS_NOT_READ[p["reason_not_evaluable"]]
    if p["status"] == "not evaluable" and p["test"] == GATE_TEST:
        return f"not read: {p['reason_not_evaluated']}"
    if p["status"] == "not evaluable" and p["test"] in (BEFORE_TEST, VERDICTS_TEST):
        return "not read: no finding of the kind it reads"
    if p["status"] == "not evaluable" and p["test"] == PLANTED_TEST:
        by_class = p["claims_and_tasks_by_class"]
        strong, weak = by_class["strongly_linked"]["tasks"], by_class["weakly_linked"]["tasks"]
        return (
            f"not read: it is read only when at least {p['tasks_needed_per_class']} tasks carry each class; "
            f"{strong} task{'s' * (strong != 1)} carr{'ies' if strong == 1 else 'y'} the strongly linked columns and "
            f"{weak} the weakly linked ones"
        )
    if p["metric"] == "exact" and p["test"] == PLANTED_TEST:
        check = PLANTED["tool_check"]
        counts = f"{check['equal']:,d} of {check['claims']:,d} claims"
        said = "every decision came out again" if p["observed"] else "not every decision came out again"
        return f"{said} ({counts})"
    if p["status"] == "not evaluable":
        return "not read: the result file gives no value"
    if p["metric"] == "exact" and p["test"] == DOMAIN_TEST:
        r = DOMAIN["recomputation"]
        counts = (
            f"every column {r['every_column_equal']:,d} of {r['findings']:,d} findings; with equal weights "
            f"{r['equal_weights_equal']:,d} of {r['findings']:,d}; sets of columns {r['column_set_decisions_equal']:,d} "
            f"of {r['column_set_decisions']:,d} decisions"
        )
        return ("every verdict came out again" if p["observed"] else "not every verdict came out again") + f" ({counts})"
    if p["metric"] == "exact" and p["test"] in V_EXACT_CONTRAST:
        checks = CONTRAST[p["test"].removeprefix("contrast_rule_")]["recomputation"]
        counts = "; ".join(f"{V_RECOMPUTED[k]} {v[0]:,d} of {v[1]:,d}" for k, v in checks.items() if k != "exact")
        return ("every value came out again" if p["observed"] else "not every value came out again") + f" ({counts})"
    if p["metric"] == "exact":
        return "every verdict came out again"
    if isinstance(p["observed"], dict):
        return c_outcome(p)
    held = V_HOLDS[p["op"]]
    digits = 3
    while held(round(p["observed"], digits), p["value"]) != held(p["observed"], p["value"]):
        digits += 1  # show as many digits as the status needs
    lead = {"lower_end": "lower end ", "upper_end": "upper end "}.get(p["bound"], "")
    return lead + number(p["observed"], digits)


V_ROWS = []
for p in VERIFIER["predictions"]["predictions"]:
    if p["status"] == "not evaluable":  # the recompute's failed validity checks, or a contrast test voided by its own
        assert (p["observed"] is None and p["test"].startswith("recompute_")) or (
            p["test"].startswith(
                (
                    "contrast_rule_",
                    DOMAIN_TEST,
                    DOMAIN_BENCHMARK_TEST,
                    BEFORE_TEST,
                    PLANTED_TEST,
                    VERDICTS_TEST,
                    TABLES_TEST,
                    DESIGNED_TEST,
                    GATE_TEST,
                    HIDDEN_TEST,
                    SEALED_TEST,
                    LINKED_TEST,
                    OUTSIDE_TEST,
                    SENTENCE_TEST,
                    ABSTRACTS_TEST,
                    CALIBRATION_TEST,
                    ROUTER_TEST,
                    BENCH_TEST,
                    INPART_TEST,
                    LABS_TEST,
                    VPART_TEST,
                    LIBR_TEST,
                    GOUT_TEST,
                )
            )
            and (p.get("voided_by_the_recomputation") or p.get("not_evaluable_because") or p["observed"] is None)
        )
    elif p["metric"] == "exact":
        assert p["op"] == "==" and p["value"] is True and (p["observed"] is True) == (p["status"] == "held")
    else:
        assert {True: "held", False: "not held"}[v_holds(p)] == p["status"], p["id"]
    group = next(name for name, tests in V_GROUPS if p["test"] in tests)
    if p["test"] == DESIGNED_TEST and p.get("setting"):
        group = DESIGNED_BY_SETTING
    test, source_name = V_TESTS[p["test"]]
    V_ROWS.append(
        {
            "id": p["id"],
            "group": group,
            "test": test,
            "prediction": v_statement(p),
            "outcome": v_outcome(p),
            "status": p["status"],
            "primary": "yes" if p["primary"] else "no",
            "source": f"sources/verifier_predictions.json; sources/verifier_{source_name}.json",
        }
    )
assert len({(row["test"], row["prediction"]) for row in V_ROWS}) == len(V_ROWS)  # no two rows say the same
for row in V_ROWS:
    for path in row["source"].split("; "):
        assert os.path.isfile(os.path.join(ROOT, path)), path
V_FIELDS = ("id", "group", "test", "prediction", "outcome", "status", "primary", "source")
with open(os.path.join(DATA, "predictions_verifier.csv"), "w", newline="", encoding="utf-8") as fo:
    w = csv.DictWriter(fo, fieldnames=V_FIELDS)
    w.writeheader()
    for group, _ in V_GROUPS:
        w.writerows(row for row in V_ROWS if row["group"] == group)

cnt = {s: sum(p["status"] == s for p in P) for s in ("held", "not held", "not read", "pending")}
v_cnt = {s: sum(row["status"] == s for row in V_ROWS) for s in ("held", "not held", "not evaluable")}
print(
    f"ok: fig1, fig2, fig3 ({len(rows3):d} rows), fig4 ({len(rows4):d} rows), fig6, fig7, fig9, fig10, "
    f"fig11 ({len(fig11_panels):d} panels), fig12 ({'written' if DOMAIN else 'no source yet'}), "
    f"domain evidence on the benchmark ({'read' if os.path.isfile(DOMAIN_BENCHMARK_PATH) else 'no source yet'}), "
    f"domain evidence before the run ({'read' if os.path.isfile(BEFORE_PATH) else 'no source yet'}), "
    f"truth planted in the benchmark's tables ({'read' if PLANTED else 'no source yet'}), "
    f"the verdicts before the final report ({'read' if os.path.isfile(VERDICTS_PATH) else 'no source yet'}), "
    f"the domain step's labels against readers ({'read' if os.path.isfile(LABELS_PATH) else 'no source yet'}), "
    f"choosing a run by the verifier's refutations ({'read' if os.path.isfile(CHOOSING_PATH) else 'no source yet'}), "
    f"the verdicts on the benchmark's tables ({'read' if TABLES else 'no source yet'}), "
    f"a test designed for each result ({'read' if os.path.isfile(DESIGNED_PATH) else 'no source yet'}), "
    f"the verifier as the gate of a loop ({'read' if os.path.isfile(GATE_PATH) else 'no source yet'}), "
    f"the rule's refutations in held-back levels ({'read' if os.path.isfile(LEVELS_PATH) else 'no source yet'}), "
    f"the verdicts with a hidden grouping ({'read' if HIDDEN else 'no source yet'}), "
    f"the verifier against sealed parts ({'read' if SEALED else 'no source yet'}), "
    f"the hidden grouping linked to a column ({'read' if LINKED else 'no source yet'}), "
    f"the verdicts against rows from other studies ({'read' if OUTSIDE else 'no source yet'}), "
    f"the verdicts with one sentence added ({'read' if SENTENCE else 'no source yet'}), "
    f"the abstracts given before the analysis ({'read' if ABSTRACTS else 'no source yet'}), "
    f"the calibration of the rule's verdicts ({'read' if os.path.isfile(CALIBRATION_PATH) else 'no source yet'}), "
    f"the evidence router ({'read' if os.path.isfile(ROUTER_PATH) else 'no source yet'}), "
    f"the rule on two other benchmarks ({'read' if os.path.isfile(BENCH_PATH) else 'no source yet'}), "
    f"the rule along a grouping recorded in part ({'read' if os.path.isfile(INPART_PATH) else 'no source yet'}), "
    f"the verdicts against withheld laboratories ({'read' if os.path.isfile(LABS_PATH) else 'no source yet'}), "
    f"the verdicts along a grouping in part ({'read' if os.path.isfile(VPART_PATH) else 'no source yet'}), "
    f"the library and the search ({'read' if os.path.isfile(LIBR_PATH) else 'no source yet'}), "
    f"the gate against withheld laboratories ({'read' if os.path.isfile(GOUT_PATH) else 'no source yet'}), "
    f"predictions ({len(P):d} rows) {cnt}, verifier predictions ({len(V_ROWS):d} rows) {v_cnt}"
)

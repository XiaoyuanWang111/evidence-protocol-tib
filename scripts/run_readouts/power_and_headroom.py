#!/usr/bin/python3
"""What each main test could show at its size, what size an effect worth showing needs, and the room left on the
hidden target. Read-only; computed from the readout files in sources/, which hold aggregates only.

For each reading the pages size, the script gives its estimate, its standard error and where both come from, the
smallest effect a test of that size shows, the power at each effect worth showing and the units that effect needs at
the same design. Normal approximation, two-sided level 0.05, power 0.80:

    smallest effect shown = (z_0.975 + z_0.80) x SE = 2.8016 x SE

SE is the readout's own standard error where it gives one (the SD over units / sqrt(n)); otherwise it is read from
the 95% interval, SE = (upper end - lower end) / (2 x 1.95996). A bootstrap interval need not be symmetric, so on the
side a result must clear SE_side = (estimate - lower end) / 1.95996 when a gain is sought and (upper end - estimate)
/ 1.95996 when a fall is sought: the power at an effect d is Phi(d / SE_side - 1.95996), and the smallest effect on
that side is 2.8016 x SE_side. The SD per unit is SE x sqrt(n), and an effect d needs ceil((2.8016 x SD / d)^2)
units at the same design. An effect is excluded when the 95% interval lies wholly on the near side of it.

Runs per system and task: with k runs of each system on every task, the per-task variance of their difference is
S + W / k, S the part that more runs cannot remove (task by system) and W the part that one run of each adds. On the
hidden target and the run score the split is read from the one-run SEs of the same comparison (each of the
protocol's two runs, and their mean, against the one baseline run): V = 32 SE^2 for each, the part the two runs
share Cov = (4 V_mean - V_first - V_second) / 2, and the protocol's run-to-run variance (V_first + V_second) / 2 - Cov.
The baseline ran once, so its run-to-run variance and the task-by-system part cannot be told apart; the readings
give each split the readouts allow, and the tasks needed at k runs are ceil(7.849 x (S + W / k) / d^2).

The few values the pages report from the experiment's log (marked † there) that this script needs have no readout
here; they are written below as constants, as scripts/build_data.py writes such values, and every value computed
from one is marked with from_the_log (true) and the source "reported from the experiment's log; no readout in this
repository".

    python scripts/run_readouts/power_and_headroom.py [OUT_DIR] [--sources DIR]

Output: sources/power_and_headroom.json and sources/power_and_headroom.txt (in OUT_DIR when one is given). With
--sources the readouts are read from DIR in place of sources/ (a folder of the same files, such as a fresh build).
"""

import json
import math
import os
import re
import sys
from statistics import NormalDist

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SRC = os.path.join(ROOT, "sources")

NORMAL = NormalDist()
Z = NORMAL.inv_cdf(0.975)  # the two-sided level 0.05
Z_POWER = NORMAL.inv_cdf(0.80)
M = Z + Z_POWER  # 2.8016
RUNS = (1, 2, 3, 4, 6, 8)  # runs of each system per task in the tables of designs
# the source of a value that no readout file holds, in the words of scripts/build_data.py
FROM_THE_LOG = "reported from the experiment's log; no readout in this repository"

# Values the pages report from the experiment's log, as they print them.
# The registered two-by-two test of the earlier version (finding 8), sealed truth under the first version of the
# measure, development judge: the effect of the protocol and of the review round, with 95% intervals, on 21 tasks.
SEALED_TRUTH_TASKS = 21
SEALED_TRUTH = {
    "sealed_truth_protocol": ("the protocol's effect on sealed truth", (-0.015, -0.104, 0.067)),
    "sealed_truth_review_round": ("the review round's effect on sealed truth", (0.074, -0.055, 0.205)),
}
# The first self-improvement loops: the positive control's effect on the run score with its 95% interval, the SD of
# the proposals' true effects, and the gates' acceptances (7 of 21 proposals, where chance gives 4.2).
FIRST_LOOPS_POSITIVE_CONTROL = (6.21, 4.33, 8.10)
FIRST_LOOPS_TRUE_EFFECT_SD = 1.87
FIRST_LOOPS_PROPOSALS, FIRST_LOOPS_EXPECTED_BY_CHANCE, FIRST_LOOPS_ACCEPTED = 21, 4.2, 7
# The numbers of development tables, worlds or findings the verifier's missed bounds were drawn from, as
# docs/what_did_not_work.md states them; no readout holds them.
DEVELOPMENT_CASES = (2, 9)
DEVELOPMENT_CASES_SOURCE = "docs/what_did_not_work.md (bounds drawn from development readings of 2 to 9 cases)"


def load(name):
    with open(os.path.join(SRC, name), encoding="utf-8") as f:
        return json.load(f)


def text(name):
    with open(os.path.join(SRC, name), encoding="utf-8") as f:
        return f.read()


def get(data, path):
    for key in path.split("."):
        data = data[key]
    return data


def found(pattern, name):
    match = re.search(pattern, text(name))
    assert match, (name, pattern)
    return match.groups()


def r6(x):
    return None if x is None else round(x, 6) + 0.0


def needed(sd, effect, multiplier=M):
    return math.ceil((multiplier * sd / effect) ** 2)


def reading(finding, what, judge, unit, units, estimate, interval, sought, source, targets, se=None, log=False):
    """One reading sized: its SE, the smallest effect it shows and, for each effect worth showing, the power and the
    units needed at the same design."""
    if se is None:
        se, se_from = (interval[1] - interval[0]) / (2 * Z), "the 95% interval"
    else:
        se_from = "the readout"
    if interval is None:
        side, read = se, (estimate - Z * se, estimate + Z * se)
    else:
        side = (estimate - interval[0]) / Z if sought == "a gain" else (interval[1] - estimate) / Z
        read = interval
    sd = se * math.sqrt(units) if units else None
    effects = []
    for effect, why in targets:
        effects.append(
            {
                "effect": r6(effect),
                "why": why,
                "power": r6(NORMAL.cdf(effect / side - Z)),
                "units_needed": needed(sd, effect) if sd else None,
                "excluded_by_the_interval": read[1] < effect if sought == "a gain" else read[0] > -effect,
            }
        )
    return {
        "finding": finding,
        "reading": what,
        "judge": judge,
        "unit": unit,
        "units": units,
        "estimate": r6(estimate),
        "interval": None if interval is None else [r6(interval[0]), r6(interval[1])],
        "interval_from": (
            "the estimate +- 1.95996 SE (no interval printed)"
            if interval is None
            else ("the experiment's log" if log else "the readout")
        ),
        "interval_read": [r6(read[0]), r6(read[1])],
        "standard_error": r6(se),
        "standard_error_from": se_from,
        "sought": sought,
        "standard_error_on_the_side_sought": r6(side),
        "sd_per_unit": r6(sd),
        "smallest_effect_shown": r6(M * se),
        "smallest_effect_shown_on_the_side_sought": r6(M * side),
        "effects_worth_showing": effects,
        "source": FROM_THE_LOG if log else source,
        "from_the_log": log,
    }


def from_readout(data, path):
    """The estimate and the 95% interval of a reading stored as {estimate, interval}."""
    x = get(data, path)
    return x["estimate"], tuple(x["interval"])


def designs(split, effects, tasks):
    """Tasks needed at k runs of each system per task, with unlimited runs, and runs needed on the given tasks."""
    out = []
    for name, (shared, per_run) in split.items():
        for effect in effects:
            cap = tasks * effect**2 / M**2  # the largest per-task variance the tasks allow for this effect
            row = {
                "split": name,
                "part_more_runs_cannot_remove": r6(shared),
                "part_one_run_of_each_adds": r6(per_run),
                "effect": r6(effect),
                "tasks_needed_at_runs_per_system_and_task": {
                    str(k): math.ceil(M**2 * (shared + per_run / k) / effect**2) for k in RUNS
                },
                "tasks_needed_with_unlimited_runs": math.ceil(M**2 * shared / effect**2) if shared > 0 else None,
                "tasks_read": tasks,
                "runs_per_system_and_task_needed_on_the_tasks_read": (
                    math.ceil(per_run / (cap - shared)) if cap > shared else None
                ),
                "smallest_effect_shown_on_the_tasks_read_at_one_run": r6(M * math.sqrt((shared + per_run) / tasks)),
            }
            out.append(row)
    return out


def binomial_tail(at_least, n, p):
    return sum(math.comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(at_least, n + 1))


def build():
    heldout = load("heldout_official_scores.json")
    confirmation = load("confirmation_scores.json")
    paper = load("scores_at_the_paper_settings.json")
    pooled = load("pooled_runs_official_protocol.json")
    readings = {}
    tasks = heldout["n_tasks"]

    # ------------------------------------------------------------------ the hidden target, protocol against baseline
    half = load("pooled_runs_official_protocol.json")["differences_from_single"]["pooled_k3"]["mean"]
    hidden_effects = (
        (1.0, f"about half of the +{half:.2f} that the best level of each card over three runs gains (finding 16)"),
        (1.5, "about three quarters of it"),
    )
    two = heldout["paired"]["protocol_two_seeds_minus_baseline"]["hidden"]
    readings["hidden_target_protocol_minus_baseline"] = reading(
        5,
        "hidden target, protocol (its two runs averaged per task) minus the baseline",
        "official",
        "task",
        tasks,
        two["mean"],
        (two["lo"], two["hi"]),
        "a gain",
        "sources/heldout_official_scores.json: paired.protocol_two_seeds_minus_baseline.hidden",
        hidden_effects,
        se=two["se"],
    )
    for judge, name in (("Claude Sonnet 5.5", "sonnet"), ("Claude Haiku 5.5", "haiku")):
        x = load(f"offline_item_runs_{name}.json")
        readings[f"hidden_target_protocol_minus_baseline_{name}"] = reading(
            5,
            f"hidden target, protocol minus the baseline ({x['runs_a']} protocol runs, {x['runs_b']} baseline runs)",
            judge,
            "task",
            x["tasks"],
            x["hidden_target"]["a_minus_b"],
            tuple(x["hidden_target"]["interval"]),
            "a gain",
            f"sources/offline_item_runs_{name}.json: hidden_target",
            hidden_effects,
        )
    final = confirmation["paired"]["hidden"]
    readings["hidden_target_final_system_minus_control"] = reading(
        10,
        "hidden target, final system minus the control (one run each)",
        "official",
        "task",
        confirmation["n_tasks"],
        final["mean"],
        (final["lo"], final["hi"]),
        "a gain",
        "sources/confirmation_scores.json: paired.hidden",
        hidden_effects,
        se=final["se"],
    )
    at_paper = paper["protocol_minus_baseline"]["hidden_target"]
    readings["hidden_target_at_the_paper_settings"] = reading(
        57,
        "hidden target, protocol minus the baseline at the paper's context limits (one run each)",
        "official",
        "task",
        paper["pairs"],
        at_paper["mean"],
        (at_paper["lower_end"], at_paper["upper_end"]),
        "a gain",
        "sources/scores_at_the_paper_settings.json: protocol_minus_baseline.hidden_target",
        hidden_effects,
        se=at_paper["standard_error"],
    )

    # ------------------------------------------------------------------ sealed truth (values of the log)
    for key, (what, (estimate, lower, upper)) in SEALED_TRUTH.items():
        readings[key] = reading(
            8,
            what + ", first version of the measure",
            "development",
            "task",
            SEALED_TRUTH_TASKS,
            estimate,
            (lower, upper),
            "a gain",
            None,
            ((0.10, "the effect the registered power was set at"), (0.05, "half of it")),
            log=True,
        )

    # ------------------------------------------------------------------ the records line
    copies_gain = heldout["check"]["official_copies_run_level"]["mean"]
    score = confirmation["paired"]["score"]
    readings["records_line_in_real_runs"] = reading(
        10,
        "run score, final system minus the control (one run each)",
        "official",
        "task",
        confirmation["n_tasks"],
        score["mean"],
        (score["lo"], score["hi"]),
        "a gain",
        "sources/confirmation_scores.json: paired.score",
        (
            (round(score["mean"], 2), "its own estimate"),
            (round(copies_gain, 2), "the gain of the copies with the records line (finding 9)"),
        ),
        se=score["se"],
    )
    kit_copies = load("kit_records_on_copies.json")
    runs, threshold = found(
        r"prediction 1: run score B - A, mean over (\d+) runs [+-][\d.]+ \(SE [\d.]+; \d+ up, \d+ down\), "
        r"needs >= \+([\d.]+)",
        "kit_records_on_copies_recheck.txt",
    )
    assert int(runs) == len(kit_copies["runs"])
    readings["kit_written_records_on_copies"] = reading(
        None,
        "run score, records line plus kit-written records minus the records line alone, on development copies",
        "Claude Sonnet 5.5",
        "run",
        int(runs),
        kit_copies["run_score_change"],
        None,
        "a gain",
        "sources/kit_records_on_copies.json: run_score_change, run_score_change_se; "
        "sources/kit_records_on_copies_recheck.txt: prediction 1",
        ((float(threshold), "the registered threshold"),),
        se=kit_copies["run_score_change_se"],
    )

    # ------------------------------------------------------------------ the later revisions
    blocks = load("value_blocks_screen.json")["registered"]["hidden"]
    (block_tasks,) = found(r"\| dev tasks (\d+)\n", "value_blocks_screen.log")
    (screen,) = found(r"hidden [+-][\d.]+ \(>= \+([\d.]+)\)", "value_blocks_screen.log")
    readings["value_blocks_revision_hidden_target"] = reading(
        None,
        "hidden target, value-blocks revision minus the protocol (three runs each per task)",
        "Claude Sonnet 5.5",
        "task",
        int(block_tasks),
        blocks["mean"],
        None,
        "a gain",
        "sources/value_blocks_screen.json: registered.hidden; sources/value_blocks_screen.log",
        ((float(screen), "the registered screen"),),
        se=blocks["se"],
    )
    kit_revision = load("kit_records_revision_official.json")["differences"]["hidden"]
    readings["kit_records_revision_hidden_target"] = reading(
        None,
        "hidden target, kit-records revision minus a control run of the protocol in the same setup (one run each)",
        "official",
        "task",
        kit_revision["n"],
        kit_revision["mean"],
        None,
        "a gain",
        "sources/kit_records_revision_official.json: differences.hidden",
        ((1.5, "the registered reading 'gain shows'"),),
        se=kit_revision["se"],
    )

    # ------------------------------------------------------------------ choosing among runs (hidden target)
    model = load("model_selectors_development_judge.json")
    development = load("evidence_selectors_development_judge_without_novelty.json")
    official = load("evidence_selectors_official.json")
    registered_gain = ((1.04, "the registered gain, half the oracle's gain"),)
    for key, finding, what, judge, data, path, name in (
        (
            "model_choice_minus_one_run",
            19,
            "the five findings a model names as the most important minus one run",
            "development",
            model,
            "minus_single.importance",
            "model_selectors_development_judge.json",
        ),
        (
            "shared_results_without_the_prior_art_item_minus_one_run",
            19,
            "one finding of each of the five groups of results most runs share minus one run, read without the "
            "prior-art item",
            "development",
            development,
            "minus_single.consensus",
            "evidence_selectors_development_judge_without_novelty.json",
        ),
        (
            "model_choice_with_abstracts_minus_without_development_judge",
            20,
            "the model's choice with abstracts of earlier literature minus without",
            "development",
            development,
            "evidence_minus_importance",
            "evidence_selectors_development_judge_without_novelty.json",
        ),
        (
            "model_choice_with_abstracts_minus_without_official_judge",
            20,
            "the model's choice with abstracts of earlier literature minus without",
            "official",
            official,
            "evidence_minus_importance",
            "evidence_selectors_official.json",
        ),
        (
            "shared_results_ranked_with_abstracts_minus_one_run_development_judge",
            21,
            "the results most runs share, ranked by the model with abstracts, minus one run",
            "development",
            development,
            "minus_single.consensus_evidence",
            "evidence_selectors_development_judge_without_novelty.json",
        ),
        (
            "shared_results_ranked_with_abstracts_minus_one_run_official_judge",
            21,
            "the results most runs share, ranked by the model with abstracts, minus one run",
            "official",
            official,
            "minus_single.consensus_evidence",
            "evidence_selectors_official.json",
        ),
    ):
        x = get(data, path)
        readings[key] = reading(
            finding,
            "hidden target, " + what,
            judge,
            "task",
            data["tasks"],
            x["mean"],
            tuple(x["interval"]),
            "a gain",
            f"sources/{name}: {path}",
            registered_gain,
        )
    chosen = load("verifier_choosing_among_runs.json")["readings"]["protocol_three_runs_official_judge"]
    chosen = chosen["run_the_verifier_refutes_least"]["hidden_target"]
    best = chosen["best_run_minus_a_run_at_random"]["estimate"]
    readings["run_the_verifier_refutes_least"] = reading(
        38,
        "hidden target, the run the verifier refutes least minus a run at random (three protocol runs a task)",
        "official",
        "task",
        chosen["tasks"],
        *from_readout(chosen, "chosen_run_minus_a_run_at_random"),
        "a gain",
        "sources/verifier_choosing_among_runs.json: readings.protocol_three_runs_official_judge."
        "run_the_verifier_refutes_least.hidden_target.chosen_run_minus_a_run_at_random",
        (
            (round(best / 2, 3), f"half of what the best run holds over a run at random ({best:.3f})"),
            (0.5, "about 0.3 of it"),
        ),
    )

    # ------------------------------------------------------------------ the verifier's verdicts and the loops
    verdicts = load("verifier_verdicts_before_the_final_report.json")
    fall = from_readout(
        verdicts,
        "written_paired.second_session_with_verdicts_minus_second_session_without_verdicts.artifact_findings_per_report",
    )
    known = ((round(-fall[0], 3), "finding 36's fall with the verdicts, a change known to help"),)
    readings["verdicts_before_the_final_report"] = reading(
        36,
        "artifact findings per report, with minus without the verdicts",
        "planted worlds",
        "world",
        verdicts["worlds"]["read"],
        *fall,
        "a fall",
        "sources/verifier_verdicts_before_the_final_report.json: written_paired."
        "second_session_with_verdicts_minus_second_session_without_verdicts.artifact_findings_per_report",
        ((round(-fall[0], 3), "its own estimate"),),
    )
    tables = load("verifier_verdicts_before_the_final_report_benchmark_tables.json")
    path = "paired.second_session_with_verdicts_minus_second_session_without_verdicts.plain_artifact_findings_per_report"
    plain = from_readout(tables, path)
    readings["verdicts_before_the_final_report_benchmark_tables"] = reading(
        39,
        "artifact findings stated with no limit per report, with minus without the verdicts",
        "benchmark tables, planted",
        "task",
        get(tables, path)["tasks"],
        *plain,
        "a fall",
        "sources/verifier_verdicts_before_the_final_report_benchmark_tables.json: " + path,
        ((round(-plain[0], 3), "its own estimate"),),
    )
    guidance = load("verifier_domain_evidence_before_the_run.json")
    readings["guidance_before_the_run"] = reading(
        34,
        "artifact findings per run, guidance minus the table alone",
        "planted worlds",
        "world",
        guidance["worlds"]["read"],
        *from_readout(
            guidance, "written_paired.with_description_and_guidance_minus_table_alone.artifact_findings_per_run"
        ),
        "a fall",
        "sources/verifier_domain_evidence_before_the_run.json: written_paired."
        "with_description_and_guidance_minus_table_alone.artifact_findings_per_run",
        known,
    )
    gate = load("verifier_gate_of_a_self_improvement_loop.json")
    final_test = gate["readings"]["final_test"]
    readings["loop_final_test_artifact_findings"] = reading(
        41,
        "artifact findings per report, the advice accepted last minus the baseline agent, on fresh worlds",
        "planted worlds",
        "world",
        final_test["artifact_findings"]["worlds"],
        *from_readout(final_test, "artifact_findings"),
        "a fall",
        "sources/verifier_gate_of_a_self_improvement_loop.json: readings.final_test.artifact_findings",
        known,
    )
    gate_against = load("verifier_gate_against_withheld_laboratories.json")
    pairs = gate_against["rounds"]["proposal_minus_current_advice"]
    every_pair = pairs["holds_minus_fails_in_the_withheld_laboratories_over_every_pair"]
    where_fell = pairs["holds_minus_fails_in_the_withheld_laboratories_where_the_refuted_share_fell"]["estimate"]
    library = load("verifier_library_and_search_before_the_run.json")
    library_hold = library["findings"]["with_minus_without"][
        "findings_that_hold_in_the_withheld_laboratories_per_report"
    ]
    library_fail = library["findings"]["with_minus_without"][
        "findings_that_fail_in_the_withheld_laboratories_per_report"
    ]
    readings["loop_against_withheld_laboratories"] = reading(
        56,
        "findings that hold minus findings that fail in the withheld laboratories per report, proposal minus the "
        "current advice, over every pair",
        "multisite tables",
        "table",
        every_pair["tables"],
        every_pair["estimate"],
        tuple(every_pair["interval"]),
        "a gain",
        "sources/verifier_gate_against_withheld_laboratories.json: rounds.proposal_minus_current_advice."
        "holds_minus_fails_in_the_withheld_laboratories_over_every_pair",
        (
            (
                0.25,
                f"about the library's effect in finding 55 ({library_hold['estimate']:+.3f} hold and "
                f"{library_fail['estimate']:+.3f} fail per report)",
            ),
            (0.5, f"about the {where_fell:.3f} over the pairs where the refuted share fell"),
        ),
    )
    other = load("verifier_other_laboratories.json")
    outside = load("verifier_outside_rows.json")["outside_minus_inside"]["the_fixed_rule"][
        "outside_rows_minus_sealed_part"
    ]
    fixed = from_readout(other, "outside_minus_inside.the_fixed_rule.withheld_laboratories_minus_sealed_part")
    readings["verdicts_against_withheld_laboratories"] = reading(
        53,
        "the fixed rule, refuted minus kept, holding in the withheld laboratories minus on the sealed part",
        "multisite tables",
        "table",
        other["coverage"]["tables_read"],
        *fixed,
        "a fall",
        "sources/verifier_other_laboratories.json: outside_minus_inside.the_fixed_rule."
        "withheld_laboratories_minus_sealed_part",
        (
            (round(-outside["estimate"], 3), "finding 46's fall on rows from other studies"),
            (round(-fixed[0], 3), "its own estimate"),
        ),
    )
    abstracts = load("verifier_abstracts_before_the_run.json")["readings"]
    abstracts = abstracts["findings_that_fail_on_the_sealed_part_per_report"]["with_minus_without"]
    readings["library_before_the_run"] = reading(
        55,
        "findings that fail in the withheld laboratories per report, with minus without the library",
        "multisite tables",
        "table",
        library["coverage"]["tables_read"],
        library_fail["estimate"],
        tuple(library_fail["interval"]),
        "a fall",
        "sources/verifier_library_and_search_before_the_run.json: findings.with_minus_without."
        "findings_that_fail_in_the_withheld_laboratories_per_report",
        (
            (round(-abstracts["estimate"], 3), "finding 48's fall in findings that fail on a sealed part"),
            (round(-library_fail["estimate"], 3), "its own estimate"),
        ),
    )
    estimate, lower, upper = FIRST_LOOPS_POSITIVE_CONTROL
    readings["first_loops_positive_control"] = reading(
        None,
        "run score, the positive control of the first self-improvement loops (a known change to the protocol, "
        "records and alternatives)",
        "development",
        None,
        None,
        estimate,
        (lower, upper),
        "a gain",
        None,
        (),
        log=True,
    )

    # ------------------------------------------------------------------ runs per system and task
    def split_of(measure):
        var = {
            name: tasks * heldout["paired"][f"protocol_{name}_minus_baseline"][measure]["se"] ** 2
            for name in ("seed_1", "seed_2", "two_seeds")
        }
        one_run = (var["seed_1"] + var["seed_2"]) / 2
        shared = (4 * var["two_seeds"] - var["seed_1"] - var["seed_2"]) / 2
        return {
            "per_task_variance_first_protocol_run_minus_baseline": r6(var["seed_1"]),
            "per_task_variance_second_protocol_run_minus_baseline": r6(var["seed_2"]),
            "per_task_variance_two_protocol_runs_averaged_minus_baseline": r6(var["two_seeds"]),
            "per_task_variance_one_protocol_run_minus_baseline": r6(one_run),
            "part_the_two_runs_share": r6(shared),
            "protocol_run_to_run_variance": r6(one_run - shared),
        }, (one_run, shared, one_run - shared)

    hidden_split, (one_run, shared, run_to_run) = split_of("hidden")
    pair_hidden = tasks * final["se"] ** 2  # finding 10: two protocol-like systems, one run each
    hidden_split["per_task_variance_final_system_minus_control"] = r6(pair_hidden)
    hidden_designs = designs(
        {
            "the shared part all the baseline's run-to-run variation (more runs help most)": (0.0, one_run),
            "the shared part all task by system (the protocol's run-to-run variance from its two runs)": (
                shared,
                run_to_run,
            ),
            "the protocol's run-to-run variance at the bound finding 10's pair sets (half its variance), the rest "
            "task by system": (one_run - pair_hidden / 2, pair_hidden / 2),
        },
        (1.0, 1.5),
        tasks,
    )
    score_split, (_, _, score_run_to_run) = split_of("score")
    environment = confirmation["environment"]
    third_run = tasks * ((environment["hi"] - environment["lo"]) / (2 * Z)) ** 2 / 1.5
    pair_score = tasks * score["se"] ** 2
    score_split["protocol_run_to_run_variance_from_its_third_run"] = r6(third_run)
    score_split["per_task_variance_final_system_minus_control"] = r6(pair_score)
    records_designs = designs(
        {
            "all of it run to run": (0.0, pair_score),
            "the run-to-run variance from the protocol's two runs, the rest task by system": (
                pair_score - 2 * score_run_to_run,
                2 * score_run_to_run,
            ),
            "the run-to-run variance from the protocol's third run, the rest task by system": (
                pair_score - 2 * third_run,
                2 * third_run,
            ),
        },
        (round(score["mean"], 2), round(copies_gain, 2)),
        tasks,
    )
    # a one-run reading against the mean of two protocol runs on the 32 tasks (the main-phenomena revision's design),
    # if its run-to-run variance is the protocol's: with no task-by-system part, and with one as large as the shared
    # part of the protocol's comparison
    lone = math.sqrt(1.5 * run_to_run / tasks)
    lone_with_shared = math.sqrt((1.5 * run_to_run + shared) / tasks)

    # ------------------------------------------------------------------ other sizes
    refuted = final_test["refuted_findings"]
    sd_refuted = (refuted["interval"][1] - refuted["interval"][0]) / (2 * Z) * math.sqrt(refuted["worlds"])
    one_sided = NORMAL.inv_cdf(1 - gate["sizes"]["gate_level"]) + Z_POWER
    worlds = gate["sizes"]["worlds_per_round"]
    per_proposal, accepted = [], 0
    for number in sorted(gate["rounds"]):
        for proposal in sorted(gate["rounds"][number]["proposals"]):
            g = gate["rounds"][number]["proposals"][proposal]["the_gate"]
            assert g["worlds"] == worlds
            per_proposal.append(abs(g["refuted_findings"]) / abs(NORMAL.inv_cdf(g["p_value"])))
            accepted += g["accepted"]
    per_proposal.sort()
    median_se = per_proposal[len(per_proposal) // 2]
    artifact = readings["loop_final_test_artifact_findings"]
    loop_text = gate_against["method"]["loop"]
    final_worlds, per_table = found_in(r"on (\d+) fresh worlds, (\w+) of each table \(the final test\)", loop_text)
    per_table = {"six": 6}[per_table]
    assert final_worlds == per_table * every_pair["tables"]
    sd_table = readings["loop_against_withheld_laboratories"]["sd_per_unit"]
    sd_pair = sd_table * math.sqrt(every_pair["of"] / every_pair["tables"])
    library_reading = readings["library_before_the_run"]
    planned_tables = library["reading"]["tables_registered"]
    se_planned = library_reading["sd_per_unit"] / math.sqrt(planned_tables)
    rule = found(
        r"run score ([+-][\d.]+) \(need >= \+([\d.]+)\), 95% lower bound ([+-][\d.]+) \(need > ([\d.]+)\)",
        "confirmation_scores.txt",
    )
    at_least, lower_above = float(rule[1]), float(rule[3])
    pass_rule = NORMAL.cdf((score["mean"] - max(at_least, lower_above + Z * score["se"])) / score["se"])
    control = readings["first_loops_positive_control"]
    other_sizes = {
        "gate_of_the_loop_on_planted_worlds": {
            "finding": 41,
            "level_one_sided": gate["sizes"]["gate_level"],
            "multiplier_one_sided": r6(one_sided),
            "worlds_per_round": worlds,
            "proposals": len(per_proposal),
            "proposals_accepted": accepted,
            "sd_of_refuted_findings_per_world_from_the_final_test": r6(sd_refuted),
            "smallest_fall_of_refuted_findings_per_report_accepted_with_power_0_80": r6(
                one_sided * sd_refuted / math.sqrt(worlds)
            ),
            "median_se_of_a_proposal_from_its_p_value": r6(median_se),
            "smallest_fall_accepted_with_power_0_80_from_the_p_values": r6(one_sided * median_se),
            "worlds_per_proposal_and_round_a_gate_on_truth_needs": {
                str(effect["effect"]): needed(artifact["sd_per_unit"], effect["effect"], one_sided)
                for effect in readings["guidance_before_the_run"]["effects_worth_showing"]
            },
            "source": (
                "sources/verifier_gate_of_a_self_improvement_loop.json: sizes, readings.final_test, "
                "rounds (the_gate of each proposal)"
            ),
            "from_the_log": False,
        },
        "final_test_of_the_loop_against_withheld_laboratories": {
            "finding": 56,
            "worlds": final_worlds,
            "worlds_per_table": per_table,
            "smallest_effect_shown_if_all_variance_is_between_tables": r6(
                M * sd_table / math.sqrt(every_pair["tables"])
            ),
            "smallest_effect_shown_if_all_variance_is_within_tables": r6(M * sd_pair / math.sqrt(final_worlds)),
            "tables_needed": {
                str(effect): {
                    "if_all_variance_is_between_tables": needed(sd_table, effect),
                    f"if_all_variance_is_within_tables_at_{per_table}_worlds_a_table": math.ceil(
                        M**2 * sd_pair**2 / per_table / effect**2
                    ),
                }
                for effect in (0.25, 0.5)
            },
            "source": (
                "sources/verifier_gate_against_withheld_laboratories.json: rounds.proposal_minus_current_advice."
                "holds_minus_fails_in_the_withheld_laboratories_over_every_pair, method.loop"
            ),
            "from_the_log": False,
        },
        "library_before_the_run_at_the_registered_tables": {
            "finding": 55,
            "tables": planned_tables,
            "power": {
                str(effect["effect"]): r6(NORMAL.cdf(effect["effect"] / se_planned - Z))
                for effect in library_reading["effects_worth_showing"]
            },
            "source": (
                "sources/verifier_library_and_search_before_the_run.json: reading.tables_registered, and the SD "
                "per table of the reading library_before_the_run"
            ),
            "from_the_log": False,
        },
        "registered_rule_of_the_records_line_in_real_runs": {
            "finding": 10,
            "mean_at_least": at_least,
            "lower_end_above": lower_above,
            "probability_the_rule_passes_at_the_estimate": r6(pass_rule),
            "source": "sources/confirmation_scores.json: paired.score; sources/confirmation_scores.txt: run-score gain",
            "from_the_log": False,
        },
        "main_phenomena_revision_design": {
            "reading": (
                "one run of a revision against the mean of two protocol runs on the 32 held-out tasks, hidden "
                "target, if its run-to-run variance is the protocol's"
            ),
            "smallest_effect_shown_with_no_task_by_system_part": r6(M * lone),
            "smallest_effect_shown_with_a_task_by_system_part_as_large_as_the_shared_part": r6(M * lone_with_shared),
            "source": "sources/heldout_official_scores.json: the split of runs_per_system_and_task.hidden_target",
            "from_the_log": False,
        },
        "first_loops": {
            "proposals": FIRST_LOOPS_PROPOSALS,
            "expected_by_chance": FIRST_LOOPS_EXPECTED_BY_CHANCE,
            "accepted": FIRST_LOOPS_ACCEPTED,
            "probability_of_as_many_acceptances_by_chance": r6(
                binomial_tail(
                    FIRST_LOOPS_ACCEPTED, FIRST_LOOPS_PROPOSALS, FIRST_LOOPS_EXPECTED_BY_CHANCE / FIRST_LOOPS_PROPOSALS
                )
            ),
            "sd_of_the_proposals_true_effects": FIRST_LOOPS_TRUE_EFFECT_SD,
            "smallest_effect_the_positive_control_shows": control["smallest_effect_shown"],
            "sd_of_the_true_effects_below_it": FIRST_LOOPS_TRUE_EFFECT_SD < control["smallest_effect_shown"],
            "source": FROM_THE_LOG,
            "from_the_log": True,
        },
        "verifier_bounds_from_development_cases": {
            "cases": list(DEVELOPMENT_CASES),
            "half_width_of_a_95_percent_interval_on_a_share_near_0_5": {
                str(n): r6(Z * 0.5 / math.sqrt(n)) for n in DEVELOPMENT_CASES
            },
            "cases_needed_for_a_half_width_of": {str(h): math.ceil((Z * 0.5 / h) ** 2) for h in (0.10, 0.05)},
            "source": DEVELOPMENT_CASES_SOURCE,
            "from_the_log": False,
        },
    }

    # ------------------------------------------------------------------ headroom of the hidden target
    cards = pooled["card_classes"]
    n_cards = sum(cards.values())
    assert pooled["runs_whose_hidden_is_not_the_card_mean"] == 0  # a run's hidden target is 10 x its cards' mean level
    lost = 10 * cards["never"] / n_cards
    headroom = {
        "runs_a_task": len(pooled["runs"]),
        "cards": n_cards,
        "cards_full_in_every_run": cards["always full"],
        "cards_reached_by_some_runs": cards["mixed"],
        "cards_no_run_reached": cards["never"],
        "one_run": r6(pooled["readings"]["single"]["mean"]),
        "best_level_of_each_card_over_two_runs": r6(pooled["readings"]["pooled_k2"]["mean"]),
        "gain_of_the_best_level_over_two_runs": r6(pooled["differences_from_single"]["pooled_k2"]["mean"]),
        "best_level_of_each_card_over_three_runs": r6(pooled["readings"]["pooled_k3"]["mean"]),
        "gain_of_the_best_level_over_three_runs": r6(pooled["differences_from_single"]["pooled_k3"]["mean"]),
        "points_held_by_the_cards_no_run_reached": r6(lost),
        "most_any_choice_among_the_three_runs_can_reach": r6(10 - lost),
        "source": "sources/pooled_runs_official_protocol.json: card_classes, readings, differences_from_single",
        "from_the_log": False,
    }
    return {
        "about": (
            "What each main test could show at its size, the units an effect worth showing needs at the same design, "
            "and the room left on the hidden target, computed from the readout files in sources/ (held-out "
            "aggregates only). Values marked from_the_log are computed from values the pages report from the "
            "experiment's log, as they print them."
        ),
        "method": {
            "smallest_effect_shown": (
                "(z_0.975 + z_0.80) x SE, power 0.80 at the two-sided level 0.05, normal " "approximation"
            ),
            "standard_error": "the readout's own where it gives one; otherwise (upper end - lower end) / (2 x 1.95996)",
            "standard_error_on_the_side_sought": (
                "(estimate - lower end) / 1.95996 for a gain, (upper end - estimate) "
                "/ 1.95996 for a fall; the power at an effect d is Phi(d / this SE - 1.95996)"
            ),
            "units_needed": "ceil((2.8016 x SD per unit / d)^2), SD per unit = SE x sqrt(units)",
            "runs_per_system_and_task": (
                "per-task variance S + W / k with k runs of each system; tasks needed " "ceil(7.849 x (S + W / k) / d^2)"
            ),
        },
        "constants": {
            "z_two_sided_level_0_05": r6(Z),
            "z_power_0_80": r6(Z_POWER),
            "multiplier": r6(M),
        },
        "readings": readings,
        "runs_per_system_and_task": {
            "hidden_target": {"split": hidden_split, "designs": hidden_designs},
            "records_line_in_real_runs": {"split": score_split, "designs": records_designs},
            "source": (
                "sources/heldout_official_scores.json: paired (the protocol's runs minus the baseline, se); "
                "sources/confirmation_scores.json: paired, environment"
            ),
            "from_the_log": False,
        },
        "other_sizes": other_sizes,
        "headroom": headroom,
    }


def found_in(pattern, value):
    match = re.search(pattern, value)
    assert match, pattern
    first, second = match.groups()
    return int(first), second


def number(x, digits=4, sign=True):
    return "none" if x is None else f"{x:{'+' if sign else ''}.{digits}f}"


def printed(out):
    lines = [
        "power_and_headroom | the smallest effect a test shows with power 0.80 at the two-sided level 0.05: "
        f"{out['constants']['multiplier']:.4f} x SE | from the readouts in sources/",
        "values marked † are computed from values reported from the experiment's log; no readout in this repository",
        "== readings: estimate [95% interval] | SE (from) | SD per unit | smallest effect shown (on the side sought)",
    ]
    for key, x in out["readings"].items():
        mark = "†" if x["from_the_log"] else ""
        units = f"{x['units']} {x['unit']}s" if x["units"] else "units not printed"
        interval = "" if x["interval"] is None else f" [{number(x['interval'][0])}, {number(x['interval'][1])}]"
        finding = f"finding {x['finding']}, " if x["finding"] else ""
        lines.append(f"   {key} ({finding}{x['judge']}, {units}): {x['reading']}")
        lines.append(
            f"      {number(x['estimate'])}{interval}{mark} | SE {number(x['standard_error'], sign=False)}{mark} "
            f"({x['standard_error_from']}) | SD {number(x['sd_per_unit'], sign=False)}{mark} | "
            f"{number(x['smallest_effect_shown'], sign=False)}{mark} "
            f"({x['sought'][2:]} side {number(x['smallest_effect_shown_on_the_side_sought'], sign=False)}{mark})"
        )
        for e in x["effects_worth_showing"]:
            excluded = e.get("excluded_by_the_interval")
            lines.append(
                f"      at {number(e['effect'], 3, sign=False)} ({e['why']}): power {e['power']:.4f}{mark}, "
                f"{e['units_needed']}{mark} {x['unit']}s needed"
                + ("" if excluded is None else (", excluded by the interval" if excluded else ", inside the interval"))
            )
    for measure, block in out["runs_per_system_and_task"].items():
        if not isinstance(block, dict):
            continue
        lines.append(f"== runs per system and task, {measure.replace('_', ' ')}: the split (per-task variances)")
        for name, value in block["split"].items():
            lines.append(f"   {name.replace('_', ' ')}: {value:.4f}")
        for row in block["designs"]:
            needed_runs = row["runs_per_system_and_task_needed_on_the_tasks_read"]
            shown = row["smallest_effect_shown_on_the_tasks_read_at_one_run"]
            at_k = ", ".join(f"{k}: {v}" for k, v in row["tasks_needed_at_runs_per_system_and_task"].items())
            lines.append(
                f"   {row['split']} (S {row['part_more_runs_cannot_remove']:.4f}, W "
                f"{row['part_one_run_of_each_adds']:.4f}), effect {row['effect']:.2f}: tasks needed at k runs {at_k}; "
                f"with unlimited runs {row['tasks_needed_with_unlimited_runs'] or 'any'}; runs needed on the "
                f"{row['tasks_read']} tasks read {needed_runs or 'none suffices'}; smallest effect shown on them at one "
                f"run {shown:.4f}"
            )
    lines.append("== other sizes")
    for name, block in out["other_sizes"].items():
        mark = "†" if block["from_the_log"] else ""
        values = "; ".join(
            f"{k.replace('_', ' ')} {json.dumps(v, ensure_ascii=False)}"
            for k, v in block.items()
            if k not in ("source", "from_the_log", "reading")
        )
        lines.append(f"   {name.replace('_', ' ')}{mark}: {values}")
    lines.append("== headroom of the hidden target, official judge, three protocol runs a task")
    h = out["headroom"]
    lines.append(
        f"   cards {h['cards']}: full in every run {h['cards_full_in_every_run']}, reached by some runs "
        f"{h['cards_reached_by_some_runs']}, reached by no run {h['cards_no_run_reached']}"
    )
    lines.append(
        f"   one run {h['one_run']:.4f}; best level of each card over two runs "
        f"{h['best_level_of_each_card_over_two_runs']:.4f} ({h['gain_of_the_best_level_over_two_runs']:+.4f}), "
        f"over three runs {h['best_level_of_each_card_over_three_runs']:.4f} "
        f"({h['gain_of_the_best_level_over_three_runs']:+.4f}); "
        f"the cards no run reached hold {h['points_held_by_the_cards_no_run_reached']:.4f} points, so no choice among "
        f"the three runs exceeds {h['most_any_choice_among_the_three_runs_can_reach']:.4f}"
    )
    return "\n".join(lines) + "\n"


def main(argv):
    global SRC
    if len(argv) >= 2 and argv[-2] == "--sources":
        SRC, argv = os.path.abspath(argv[-1]), argv[:-2]
    if len(argv) > 1 or any(a.startswith("-") for a in argv):
        print("usage: power_and_headroom.py [OUT_DIR] [--sources DIR]")
        return 2
    out_dir = os.path.abspath(argv[0]) if argv else SRC
    out = build()
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "power_and_headroom.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1, sort_keys=True)
        f.write("\n")
    with open(os.path.join(out_dir, "power_and_headroom.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write(printed(out))
    print("wrote", os.path.join(out_dir, "power_and_headroom.json"), "and power_and_headroom.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

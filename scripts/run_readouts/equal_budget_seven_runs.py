#!/usr/bin/python3
"""Can more runs of the baseline, with a perfect selector, reach one run of the protocol? Read-only.

The registered readout of the equal-budget test. It reads the best of seven new baseline runs per held-out task
against one protocol run (Sonnet judge), and the best of the first four as a check. The script was frozen before any
score of the second scoring session existed.

The first four new runs are stage 1, which equal_budget_four_runs.py reads on its own, and the other three stage 2.
Each stage is scored together with the same two anchor runs, a baseline run and a protocol run: stage 1 in the judge
folder sonnet_first_session (session 1), stage 2 in sonnet_second_session (session 2). Both sessions use Claude Sonnet
5.5, one scoring per run, lists ordered by task.

Join rule. For each anchor, d = mean over tasks of (session-2 score - session-1 score), paired by task:
    d_0 on baseline s0, d_7 on protocol s7. The rule holds when |d_0| <= 2 and |d_7| <= 2.
    holds  -> mode "joined": every baseline run has the score of the session that scored it, and V(t) is the
                session-1 score of protocol s7 (the V of stage 1).
    fails  -> the sessions are not mixed. s11-s14 are scored again in session 2 and this script is run with
                --mode session2: every score, V included, comes from session 2.

Per task t, with a run's score = run_score_0_100:
    V(t)    the protocol s7 run
    B_k(t)  the highest score among k of the seven baseline runs, averaged over the ways to choose the k seeds. The
            choice uses the judge's own score with hindsight: no rule that picks one of the k runs can score higher.
    D_k     mean over tasks of V(t) - B_k(t), with a 95% percentile bootstrap over tasks (10,000, default_rng(0))
Two readings. "missing_as_0" (primary): a run without a score counts as 0, on both sides. "scored": only runs with a
score; for a given k a task is dropped when a choice of k seeds holds no scored run, or when V(t) has no score.

Registered readings:
    prediction 1 at k = 7, primary reading: the interval of D_7 above 0 -> the baseline with r_7 times the budget and a perfect
        selector does not reach one protocol run; else -> sampling at that budget recovers the gain under this judge
    budget ratio r_k = k x (mean calls, prompt tokens, output tokens of the seven baseline seeds) / (the same of
        protocol s7); at 0.95 or more by prompt tokens the wording is "the same budget", below it "r_7 times the budget"
Descriptive only (they do not change the verdict; mode "joined"):
    (a) V from session 2; V as the mean of the two sessions
    (b) the session-2 baseline scores minus d_0 before the maximum is taken
    (c) B_4 over s11-s14 alone: it must equal stage 1's value
    (d) the mean of each seed, the SD of the seed means; B_8 with s0 (session-1 score) among the baseline runs
    (e) retest of the anchors: over the runs scored in both sessions, the mean absolute difference and the SD of
        the difference of the two scores of one run
    (f) reference: protocol s1, s2 of the earlier session (judge folder sonnet_first_scoring) minus B_7 over scored runs
    (g) the mean hidden target of each group

Where the files are, from environment variables (a relative path is taken from the current directory):
    READOUT_EVALS_ROOT    the judges' score folders: <root>/<judge>/<system>/<task>/s<seed>/final/ with
                          final_scoring_result.json, and a marker file s<seed>.done beside each scored run
                          (default: evals)
    READOUT_RUNS_ROOT     the run folders: <root>/<system>/<task>/s<seed>/run_receipt.json (default: runs)
    READOUT_TASK_LISTS    the folder that holds heldout_tasks.txt, one task per line (default: tasks)

    python3 equal_budget_seven_runs.py --counts-dir DIR [--mode joined|session2] [--json-out FILE] [--aggregates-out FILE]
    python3 equal_budget_seven_runs.py --selftest

--counts-dir holds counts_baseline_s<seed>.json for the seven seeds and counts_protocol_s7.json, as
`phase_cost.py count` writes them. --json-out gets every per-task value (held-out: it stays out of the
repository); --aggregates-out gets aggregates only (no task name, no per-task value).

Output: sources/equal_budget_seven_runs.json.
"""
import argparse
import itertools
import json
import os
import sys

EVALS = os.path.abspath(os.environ.get("READOUT_EVALS_ROOT", "evals"))
RUNS = os.path.abspath(os.environ.get("READOUT_RUNS_ROOT", "runs"))
TASK_LISTS = os.path.abspath(os.environ.get("READOUT_TASK_LISTS", "tasks"))
LABEL_1 = "sonnet_first_session"
LABEL_2 = "sonnet_second_session"
LABEL_EARLIER = "sonnet_first_scoring"
BASE, PROTOCOL, PROTOCOL_SEED, OLD_SEED = "baseline", "protocol", "s7", "s0"
SEEDS_1 = ("s11", "s12", "s13", "s14")
SEEDS_2 = ("s15", "s16", "s17")
PROTOCOL_SEEDS_EARLIER = ("s1", "s2")
RESAMPLES = 10000
DRIFT_LIMIT = 2.0
BUDGET_FLOOR = 0.95
MEASURES = ("calls_total", "prompt_tokens", "output_tokens")
READINGS = ("missing_as_0", "scored")
MODES = ("joined", "session2")


def read_run(label, arm, task, seed):
    """The run block of the judge's result, or None: the rule of the other readouts (the .done marker, a readable result)."""
    base = os.path.join(EVALS, label, arm, task, seed)
    if not os.path.exists(base + ".done"):
        return None
    try:
        with open(os.path.join(base, "final", "final_scoring_result.json"), encoding="utf-8") as f:
            run = json.load(f)["run_results"][0]["run"]
        float(run["top_discovery_quality_0_80"])
        float(run["deterministic_false_claim_penalty_0_10"])
        return {"run": float(run["run_score_0_100"]), "hidden": float(run["hidden_target_recovery_0_10"])}
    except (OSError, TypeError, KeyError, IndexError, ValueError):
        return None


def receipt_status(arm, task, seed):
    try:
        with open(os.path.join(RUNS, arm, task, seed, "run_receipt.json"), encoding="utf-8") as f:
            return str(json.load(f).get("status"))
    except (OSError, ValueError):
        return "no_receipt"


def best_of_k(values, k, reading):
    """B_k of one task. values: one score or None per baseline run."""
    picks = []
    for choice in itertools.combinations(values, k):
        if reading == "missing_as_0":
            picks.append(max(0.0 if v is None else v for v in choice))
        else:
            scored = [v for v in choice if v is not None]
            if not scored:
                return None
            picks.append(max(scored))
    return sum(picks) / len(picks)


def one_side(value, reading):
    if value is None:
        return 0.0 if reading == "missing_as_0" else None
    return value


def paired(np, rng, a, b):
    keep = [i for i in range(len(a)) if a[i] is not None and b[i] is not None]
    if not keep:
        return {"tasks": 0}
    d = np.array([a[i] - b[i] for i in keep], dtype=float)
    draws = rng.integers(0, len(keep), size=(RESAMPLES, len(keep)))
    means = d[draws].mean(axis=1)
    return {
        "tasks": len(keep),
        "mean": float(d.mean()),
        "interval": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
        "tasks_above_0": int((d > 0).sum()),
        "tasks_below_0": int((d < 0).sum()),
    }


def mean_of(values):
    got = [v for v in values if v is not None]
    return {"tasks": len(got), "mean": (sum(got) / len(got)) if got else None}


def mean_of_two(a, b, reading):
    """V as the mean of the two sessions' scores of one run."""
    if reading == "missing_as_0":
        return (one_side(a, reading) + one_side(b, reading)) / 2
    got = [v for v in (a, b) if v is not None]
    return (sum(got) / len(got)) if got else None


def retest(np, first, second):
    """Over the runs scored in both sessions: how far the two scores of one run lie apart."""
    d = [second[i] - first[i] for i in range(len(first)) if first[i] is not None and second[i] is not None]
    if len(d) < 2:
        return {"runs": len(d)}
    d = np.array(d, dtype=float)
    return {"runs": len(d), "mean_absolute_difference": float(np.abs(d).mean()), "sd_of_difference": float(d.std(ddof=1))}


def differences(np, rng, v, rows, n, reading):
    """B_k and D_k for k = 1..n, and the gain of each further run."""
    block = {"protocol_one_run": mean_of(v), "baseline_best_of_k": {}, "difference_by_k": {}, "gain_of_each_further_run": {}}
    previous = None
    for k in range(1, n + 1):
        b = [best_of_k(row, k, reading) for row in rows]
        block["baseline_best_of_k"][str(k)] = mean_of(b)
        block["difference_by_k"][str(k)] = paired(np, rng, v, b)
        if previous is not None:
            block["gain_of_each_further_run"][str(k)] = paired(np, rng, b, previous)
        previous = b
    return block


def readout(np, tasks, mode, score, hidden, counts):
    """score(label, arm, task, seed) and hidden(...) give a number or None. counts: {(arm, seed): {task: measures}}."""
    assert mode in MODES, mode
    rng = np.random.default_rng(0)
    seeds = list(SEEDS_1) + list(SEEDS_2)
    n = len(seeds)
    label_of = {s: (LABEL_1 if mode == "joined" else LABEL_2) for s in SEEDS_1}
    label_of.update({s: LABEL_2 for s in SEEDS_2})
    rows = [[score(label_of[s], BASE, t, s) for s in seeds] for t in tasks]
    old_1 = [score(LABEL_1, BASE, t, OLD_SEED) for t in tasks]
    old_2 = [score(LABEL_2, BASE, t, OLD_SEED) for t in tasks]
    protocol_1 = [score(LABEL_1, PROTOCOL, t, PROTOCOL_SEED) for t in tasks]
    protocol_2 = [score(LABEL_2, PROTOCOL, t, PROTOCOL_SEED) for t in tasks]
    out = {"tasks": len(tasks), "mode": mode, "seeds": seeds, "seeds_stage_1": list(SEEDS_1), "seeds_stage_2": list(SEEDS_2), "resamples": RESAMPLES}
    first = len(SEEDS_1)
    out["runs"] = {
        "baseline_stage_1": {"runs": first * len(tasks), "scored": sum(v is not None for row in rows for v in row[:first])},
        "baseline_stage_2": {"runs": (n - first) * len(tasks), "scored": sum(v is not None for row in rows for v in row[first:])},
        "baseline_main_run_session_1": {"runs": len(tasks), "scored": sum(v is not None for v in old_1)},
        "baseline_main_run_session_2": {"runs": len(tasks), "scored": sum(v is not None for v in old_2)},
        "protocol_third_seed_session_1": {"runs": len(tasks), "scored": sum(v is not None for v in protocol_1)},
        "protocol_third_seed_session_2": {"runs": len(tasks), "scored": sum(v is not None for v in protocol_2)},
    }

    # budget: the budget of k baseline runs against one protocol run
    budget = None
    if counts is not None:
        def mean_measure(keys, measure):
            values = [counts[key][t][measure] for key in keys for t in tasks if t in counts[key]]
            return sum(values) / len(values), len(values)

        keys = [(BASE, s) for s in seeds]
        budget = {"baseline_run": {}, "protocol_run": {}, "ratio_by_k": {}}
        for measure in MEASURES:
            budget["baseline_run"][measure], budget["baseline_run"]["runs"] = mean_measure(keys, measure)
            budget["protocol_run"][measure], budget["protocol_run"]["runs"] = mean_measure([(PROTOCOL, PROTOCOL_SEED)], measure)
        for k in range(1, n + 2):
            budget["ratio_by_k"][str(k)] = {measure: k * budget["baseline_run"][measure] / budget["protocol_run"][measure] for measure in MEASURES}
        out["budget"] = budget

    # join rule: the drift of each anchor between the sessions
    drift_0 = paired(np, rng, old_2, old_1)
    drift_7 = paired(np, rng, protocol_2, protocol_1)
    holds = all(d.get("tasks", 0) > 0 and abs(d["mean"]) <= DRIFT_LIMIT for d in (drift_0, drift_7))
    out["join"] = {
        "baseline_main_run_session_2_minus_1": drift_0,
        "protocol_third_seed_session_2_minus_1": drift_7,
        "limit": DRIFT_LIMIT,
        "holds": holds,
        "retest": {"baseline_main_run": retest(np, old_1, old_2), "protocol_third_seed": retest(np, protocol_1, protocol_2)},
    }
    per_task = {"tasks": tasks, "seeds": seeds, "baseline": rows, "main_run_session_1": old_1, "main_run_session_2": old_2,
                "protocol_third_seed_session_1": protocol_1, "protocol_third_seed_session_2": protocol_2}
    if mode == "joined" and not holds:
        out["prediction_1"] = {"k": n, "verdict": "not read: the join rule fails, the two sessions are not mixed (score s11-s14 again in session 2 and read with --mode session2)"}
        return out, per_task

    protocol = protocol_1 if mode == "joined" else protocol_2
    old = old_1 if mode == "joined" else old_2
    out["readings"] = {}
    for reading in READINGS:
        v = [one_side(x, reading) for x in protocol]
        block = differences(np, rng, v, rows, n, reading)
        # (d): s0 (of the earlier runs) among the baseline runs
        with_old = [best_of_k(row + [old[i]], n + 1, reading) for i, row in enumerate(rows)]
        block["with_main_run"] = {"baseline_best_of_k": mean_of(with_old), "difference": paired(np, rng, v, with_old)}
        out["readings"][reading] = block

    primary = out["readings"]["missing_as_0"]["difference_by_k"][str(n)]
    r1 = {"k": n, "difference": primary}
    if primary.get("tasks", 0) == 0:
        r1["verdict"] = "not read"
    elif primary["interval"][0] > 0:
        r1["verdict"] = "the interval lies above 0: the baseline's best of %d does not reach one protocol run" % n
    else:
        r1["verdict"] = "the interval includes 0 or lies below it: sampling at this budget recovers the gain under this judge"
    if budget is not None:
        ratio = budget["ratio_by_k"][str(n)]["prompt_tokens"]
        r1["budget_ratio_prompt_tokens"] = ratio
        r1["budget_wording"] = "the same budget" if ratio >= BUDGET_FLOOR else "%.2f times the budget" % ratio
    out["prediction_1"] = r1

    sensitivity = {}
    if mode == "joined":
        # (a) V from session 2, and V as the mean of the two sessions
        for name in ("protocol_from_session_2", "protocol_mean_of_sessions"):
            sensitivity[name] = {}
            for reading in READINGS:
                if name == "protocol_from_session_2":
                    v = [one_side(x, reading) for x in protocol_2]
                else:
                    v = [mean_of_two(protocol_1[i], protocol_2[i], reading) for i in range(len(tasks))]
                b = [best_of_k(row, n, reading) for row in rows]
                sensitivity[name][reading] = {"protocol_one_run": mean_of(v), "difference": paired(np, rng, v, b)}
        # (b) the session-2 baseline scores minus the baseline anchor's drift
        shift = drift_0["mean"]
        shifted = [[v if (v is None or s in SEEDS_1) else v - shift for s, v in zip(seeds, row)] for row in rows]
        sensitivity["session_2_baseline_minus_d0"] = {"shift": shift}
        for reading in READINGS:
            v = [one_side(x, reading) for x in protocol_1]
            b = [best_of_k(row, n, reading) for row in shifted]
            sensitivity["session_2_baseline_minus_d0"][reading] = {"baseline_best_of_k": mean_of(b), "difference": paired(np, rng, v, b)}
    out["sensitivity"] = sensitivity

    # (c) stage 1 alone: B_4 over s11-s14 and its difference from V
    stage_1 = {}
    for reading in READINGS:
        v = [one_side(x, reading) for x in protocol]
        b = [best_of_k(row[:first], first, reading) for row in rows]
        stage_1[reading] = {"baseline_best_of_k": mean_of(b), "difference": paired(np, rng, v, b)}
    out["stage_1_alone"] = stage_1

    # (d) seed means (missing as 0, and over scored runs) and their SD
    seed_means = [sum(0.0 if row[j] is None else row[j] for row in rows) / len(tasks) for j in range(n)]
    out["seed_means"] = {
        "missing_as_0": seed_means,
        "scored": [mean_of([row[j] for row in rows])["mean"] for j in range(n)],
        "sd_missing_as_0": float(np.std(seed_means, ddof=1)),
        "mean_stage_1": sum(seed_means[:first]) / first,
        "mean_stage_2": sum(seed_means[first:]) / (n - first),
        "main_run_session_1": mean_of(old_1),
        "main_run_session_2": mean_of(old_2),
    }

    # (f) reference: the protocol seeds of the earlier scoring minus B_7 over scored runs
    both = [mean_of([score(LABEL_EARLIER, PROTOCOL, t, s) for s in PROTOCOL_SEEDS_EARLIER])["mean"] for t in tasks]
    best = [best_of_k(row, n, "scored") for row in rows]
    out["reference_earlier_scoring_minus_best_of_n"] = paired(np, rng, both, best)

    # (g) hidden target, means over scored runs
    out["hidden_target"] = {
        "baseline_seven_seeds": mean_of([hidden(label_of[s], BASE, t, s) for t in tasks for s in seeds]),
        "baseline_main_run_session_1": mean_of([hidden(LABEL_1, BASE, t, OLD_SEED) for t in tasks]),
        "baseline_main_run_session_2": mean_of([hidden(LABEL_2, BASE, t, OLD_SEED) for t in tasks]),
        "protocol_third_seed_session_1": mean_of([hidden(LABEL_1, PROTOCOL, t, PROTOCOL_SEED) for t in tasks]),
        "protocol_third_seed_session_2": mean_of([hidden(LABEL_2, PROTOCOL, t, PROTOCOL_SEED) for t in tasks]),
    }
    return out, per_task


def fmt(v):
    return "  -  " if v is None else "%.2f" % v


def ci(d):
    if not d.get("tasks"):
        return "not read"
    return "%+.2f [%+.2f, %+.2f] (%d tasks, %d up, %d down)" % (d["mean"], d["interval"][0], d["interval"][1], d["tasks"], d["tasks_above_0"], d["tasks_below_0"])


def show(out):
    n = len(out["seeds"])
    print("equal_budget_seven_runs | mode %s | %d held-out tasks | baseline seeds %s" % (out["mode"], out["tasks"], " ".join(out["seeds"])))
    for name, block in out["runs"].items():
        print("  runs %-24s %3d, with a score %3d" % (name, block["runs"], block["scored"]))
    if "run_status" in out:
        print("  receipts of the baseline runs: %s" % json.dumps(out["run_status"], sort_keys=True))
    if "budget" in out:
        b = out["budget"]
        print("-- budget: a baseline run %.1f calls, %.2f M prompt tokens, %.1f k output tokens; a protocol run %.1f, %.2f M, %.1f k" % (
            b["baseline_run"]["calls_total"], b["baseline_run"]["prompt_tokens"] / 1e6, b["baseline_run"]["output_tokens"] / 1e3,
            b["protocol_run"]["calls_total"], b["protocol_run"]["prompt_tokens"] / 1e6, b["protocol_run"]["output_tokens"] / 1e3))
        for k in range(1, n + 2):
            r = b["ratio_by_k"][str(k)]
            print("   k=%d: %.2f of the calls, %.2f of the prompt tokens, %.2f of the output tokens" % (k, r["calls_total"], r["prompt_tokens"], r["output_tokens"]))
    j = out["join"]
    print("-- join rule (limit %.1f): baseline s0 session 2 - 1 %s; protocol s7 session 2 - 1 %s; holds: %s" % (
        j["limit"], ci(j["baseline_main_run_session_2_minus_1"]), ci(j["protocol_third_seed_session_2_minus_1"]), j["holds"]))
    for name in ("baseline_main_run", "protocol_third_seed"):
        r = j["retest"][name]
        if "sd_of_difference" in r:
            print("   retest %s: %d runs, mean absolute difference %.2f, SD of the difference %.2f" % (name, r["runs"], r["mean_absolute_difference"], r["sd_of_difference"]))
    if "readings" not in out:
        print("-- prediction 1: %s" % out["prediction_1"]["verdict"])
        return
    for reading in READINGS:
        block = out["readings"][reading]
        print("-- reading %s: one protocol run %s (%d tasks)" % (reading, fmt(block["protocol_one_run"]["mean"]), block["protocol_one_run"]["tasks"]))
        for k in range(1, n + 1):
            d = block["difference_by_k"][str(k)]
            g = block["gain_of_each_further_run"].get(str(k))
            print("   k=%d: baseline best of k %s | protocol - best of k %s%s" % (
                k, fmt(block["baseline_best_of_k"][str(k)]["mean"]), ci(d), "" if g is None else " | gain of run %d %s" % (k, ci(g))))
        w = block["with_main_run"]
        print("   (d) with s0 (k=%d): best %s | protocol - best %s" % (n + 1, fmt(w["baseline_best_of_k"]["mean"]), ci(w["difference"])))
    r1 = out["prediction_1"]
    print("-- prediction 1 (primary, k=%d): %s -> %s%s" % (r1["k"], ci(r1["difference"]), r1["verdict"], "" if "budget_wording" not in r1 else " [%s]" % r1["budget_wording"]))
    for name, block in out["sensitivity"].items():
        for reading in READINGS:
            extra = ""
            if "protocol_one_run" in block[reading]:
                extra = "one protocol run %s | " % fmt(block[reading]["protocol_one_run"]["mean"])
            if "baseline_best_of_k" in block[reading]:
                extra = "shift %+.2f, baseline best of %d %s | " % (block["shift"], n, fmt(block[reading]["baseline_best_of_k"]["mean"]))
            print("-- sensitivity %s, %s: %sprotocol - best of %d %s" % (name, reading, extra, n, ci(block[reading]["difference"])))
    for reading in READINGS:
        s = out["stage_1_alone"][reading]
        print("-- (c) stage 1 alone, %s: best of %d over %s %s | protocol - best %s" % (
            reading, len(out["seeds_stage_1"]), " ".join(out["seeds_stage_1"]), fmt(s["baseline_best_of_k"]["mean"]), ci(s["difference"])))
    m = out["seed_means"]
    print("-- (d) seed means (missing as 0) %s; SD %s; stage 1 %s, stage 2 %s; s0 session 1 %s, session 2 %s" % (
        " ".join(fmt(x) for x in m["missing_as_0"]), fmt(m["sd_missing_as_0"]), fmt(m["mean_stage_1"]), fmt(m["mean_stage_2"]),
        fmt(m["main_run_session_1"]["mean"]), fmt(m["main_run_session_2"]["mean"])))
    print("-- (f) reference: protocol s1, s2 of the earlier scoring - best of %d (scored) %s" % (n, ci(out["reference_earlier_scoring_minus_best_of_n"])))
    h = out["hidden_target"]
    print("-- (g) hidden target (means over scored runs): baseline seven seeds %s; s0 %s / %s; protocol s7 %s / %s (session 1 / 2)" % (
        fmt(h["baseline_seven_seeds"]["mean"]), fmt(h["baseline_main_run_session_1"]["mean"]), fmt(h["baseline_main_run_session_2"]["mean"]),
        fmt(h["protocol_third_seed_session_1"]["mean"]), fmt(h["protocol_third_seed_session_2"]["mean"])))


def selftest():
    import numpy as np

    assert best_of_k([10.0, 30.0, 20.0], 2, "scored") == (30.0 + 20.0 + 30.0) / 3
    assert best_of_k([10.0, None, 20.0], 1, "missing_as_0") == 10.0
    assert best_of_k([None, None, 20.0], 2, "scored") is None
    assert mean_of_two(60.0, None, "missing_as_0") == 30.0 and mean_of_two(60.0, None, "scored") == 60.0
    assert mean_of_two(None, None, "scored") is None
    tasks = ["t%d" % i for i in range(6)]
    seeds = list(SEEDS_1) + list(SEEDS_2)
    table = {}
    for i, t in enumerate(tasks):
        for j, s in enumerate(seeds):
            # seed j scores 50 + i + j: the best of all seven is s17 with 56 + i, the best of stage 1 is s14 with 53 + i
            table[(LABEL_1 if s in SEEDS_1 else LABEL_2, BASE, t, s)] = 50.0 + i + j
            table[(LABEL_2, BASE, t, s)] = 50.0 + i + j
        table[(LABEL_1, BASE, t, OLD_SEED)] = 51.0 + i
        table[(LABEL_2, BASE, t, OLD_SEED)] = 52.0 + i  # d_0 = +1
        table[(LABEL_1, PROTOCOL, t, PROTOCOL_SEED)] = 70.0 + i
        table[(LABEL_2, PROTOCOL, t, PROTOCOL_SEED)] = 69.0 + i  # d_7 = -1
        for s in PROTOCOL_SEEDS_EARLIER:
            table[(LABEL_EARLIER, PROTOCOL, t, s)] = 71.0 + i
    del table[(LABEL_2, BASE, "t0", "s17")]
    counts = {(BASE, s): {t: {"calls_total": 30, "prompt_tokens": 2e6, "output_tokens": 2e4} for t in tasks} for s in seeds}
    counts[(PROTOCOL, PROTOCOL_SEED)] = {t: {"calls_total": 210, "prompt_tokens": 14e6, "output_tokens": 16e4} for t in tasks}

    def run(mode, values):
        return readout(np, tasks, mode, lambda *key: values.get(key), lambda *key: 1.0 if key in values else None, counts)

    out, per_task = run("joined", table)
    primary, scored = out["readings"]["missing_as_0"], out["readings"]["scored"]
    assert out["join"]["holds"] and abs(out["join"]["baseline_main_run_session_2_minus_1"]["mean"] - 1.0) < 1e-9
    assert abs(out["join"]["protocol_third_seed_session_2_minus_1"]["mean"] + 1.0) < 1e-9
    assert out["join"]["retest"]["baseline_main_run"] == {"runs": 6, "mean_absolute_difference": 1.0, "sd_of_difference": 0.0}
    # best of 7: 56 + i, and 55 for t0 (its s17 run has no score) in both readings
    best7 = (55.0 + sum(56.0 + i for i in range(1, 6))) / 6
    assert abs(primary["baseline_best_of_k"]["7"]["mean"] - best7) < 1e-9 and abs(scored["baseline_best_of_k"]["7"]["mean"] - best7) < 1e-9
    assert abs(primary["difference_by_k"]["7"]["mean"] - (15.0 + 14.0 * 5) / 6) < 1e-9
    assert scored["difference_by_k"]["7"]["tasks"] == 6 and scored["difference_by_k"]["1"]["tasks"] == 5
    # best of 1 = the mean of the seven runs: 53 + i, and (50 + ... + 55 + 0) / 7 for t0
    assert abs(primary["baseline_best_of_k"]["1"]["mean"] - (315.0 / 7 + sum(53.0 + i for i in range(1, 6))) / 6) < 1e-9
    assert out["prediction_1"]["verdict"].startswith("the interval lies above 0") and out["prediction_1"]["k"] == 7
    assert abs(out["budget"]["ratio_by_k"]["7"]["prompt_tokens"] - 1.0) < 1e-12 and out["prediction_1"]["budget_wording"] == "the same budget"
    assert abs(out["budget"]["ratio_by_k"]["7"]["calls_total"] - 1.0) < 1e-12
    # (a): V from session 2 is one point lower, the mean of the sessions half a point lower
    s = out["sensitivity"]
    assert abs(s["protocol_from_session_2"]["missing_as_0"]["difference"]["mean"] - ((15.0 + 14.0 * 5) / 6 - 1.0)) < 1e-9
    assert abs(s["protocol_mean_of_sessions"]["missing_as_0"]["difference"]["mean"] - ((15.0 + 14.0 * 5) / 6 - 0.5)) < 1e-9
    # (b): the session-2 baseline scores minus d_0 = 1: best of 7 becomes 55 + i, and 54 for t0
    assert abs(s["session_2_baseline_minus_d0"]["shift"] - 1.0) < 1e-9
    assert abs(s["session_2_baseline_minus_d0"]["missing_as_0"]["baseline_best_of_k"]["mean"] - (54.0 + sum(55.0 + i for i in range(1, 6))) / 6) < 1e-9
    # (c): stage 1 alone: best of s11-s14 is 53 + i
    assert abs(out["stage_1_alone"]["missing_as_0"]["baseline_best_of_k"]["mean"] - sum(53.0 + i for i in range(6)) / 6) < 1e-9
    # (d): with s0 (session 1: 51 + i) nothing changes
    assert abs(primary["with_main_run"]["baseline_best_of_k"]["mean"] - best7) < 1e-9
    assert abs(out["seed_means"]["missing_as_0"][0] - 52.5) < 1e-9 and abs(out["seed_means"]["missing_as_0"][6] - (58.5 * 6 - 56.0) / 6) < 1e-9
    assert out["reference_earlier_scoring_minus_best_of_n"]["tasks"] == 6
    assert out["runs"]["baseline_stage_1"] == {"runs": 24, "scored": 24} and out["runs"]["baseline_stage_2"] == {"runs": 18, "scored": 17}
    assert "t0" not in json.dumps(out)
    show(out)

    # the join rule fails on one anchor: nothing is read in mode joined; mode session2 reads session-2 scores only
    drifted = dict(table)
    for i, t in enumerate(tasks):
        drifted[(LABEL_2, PROTOCOL, t, PROTOCOL_SEED)] = 67.0 + i  # d_7 = -3
    out2, _ = run("joined", drifted)
    assert not out2["join"]["holds"] and "readings" not in out2 and out2["prediction_1"]["verdict"].startswith("not read")
    show(out2)
    out3, _ = run("session2", drifted)
    assert abs(out3["readings"]["missing_as_0"]["protocol_one_run"]["mean"] - (67.0 + 2.5)) < 1e-9
    assert abs(out3["readings"]["missing_as_0"]["difference_by_k"]["7"]["mean"] - ((12.0 + 11.0 * 5) / 6)) < 1e-9
    assert out3["sensitivity"] == {} and out3["prediction_1"]["verdict"].startswith("the interval lies above 0")
    # the baseline wins: the other verdict
    lost = dict(table)
    for t in tasks:
        lost[(LABEL_1, PROTOCOL, t, PROTOCOL_SEED)] = 55.0
        lost[(LABEL_2, PROTOCOL, t, PROTOCOL_SEED)] = 55.0
    out4, _ = run("joined", lost)
    assert out4["prediction_1"]["verdict"].startswith("the interval includes 0")
    print("SELFTEST OK")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=MODES, default="joined")
    ap.add_argument("--counts-dir")
    ap.add_argument("--json-out")
    ap.add_argument("--aggregates-out")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    if args.selftest:
        return selftest()
    import numpy as np

    with open(os.path.join(TASK_LISTS, "heldout_tasks.txt"), encoding="utf-8") as f:
        tasks = [line.strip() for line in f if line.strip()]
    assert len(tasks) == 32, len(tasks)
    cache = {}

    def run_block(label, arm, task, seed):
        key = (label, arm, task, seed)
        if key not in cache:
            cache[key] = read_run(label, arm, task, seed)
        return cache[key]

    def score(label, arm, task, seed):
        block = run_block(label, arm, task, seed)
        return None if block is None else block["run"]

    def hidden(label, arm, task, seed):
        block = run_block(label, arm, task, seed)
        return None if block is None else block["hidden"]

    seeds = list(SEEDS_1) + list(SEEDS_2)
    counts = None
    if args.counts_dir:
        counts = {}
        for arm, seed in [(BASE, s) for s in seeds] + [(PROTOCOL, PROTOCOL_SEED)]:
            with open(os.path.join(args.counts_dir, "counts_%s_%s.json" % (arm, seed)), encoding="utf-8") as f:
                counts[(arm, seed)] = json.load(f)["runs"]
    out, per_task = readout(np, tasks, args.mode, score, hidden, counts)
    status = {}
    for t in tasks:
        for s in seeds:
            name = receipt_status(BASE, t, s)
            status[name] = status.get(name, 0) + 1
    out["run_status"] = status
    show(out)
    if args.aggregates_out:
        with open(args.aggregates_out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(out, f, indent=1, sort_keys=True)
            f.write("\n")
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8", newline="\n") as f:
            json.dump({"aggregates": out, "per_task": per_task}, f, indent=1, sort_keys=True)
            f.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

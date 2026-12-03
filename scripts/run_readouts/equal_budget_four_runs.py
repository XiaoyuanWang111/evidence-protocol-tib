#!/usr/bin/python3
"""Can more runs of the baseline, with a perfect selector, reach one run of the protocol? First stage. Read-only.

The registered readout of the first stage of the equal-budget test: four new baseline runs per
held-out task, read out first. equal_budget_seven_runs.py reads both stages. The script was frozen before
any score of the first scoring session existed.

Systems and scores:
    baseline s11, s12, ...   new baseline runs on the 32 held-out tasks, later runs (the seeds of --seeds)
    baseline s0              anchor 1: the baseline run of the main comparison (earlier runs), scored again
    protocol s7              anchor 2: the protocol's control run of the held-out confirmation (later runs)
all scored once by Claude Sonnet 5.5 in one list ordered by task: the judge folder sonnet_first_session. The folder
sonnet_first_scoring holds the earlier Sonnet scores of baseline s0 and protocol s1, s2.

Per task t, with a run's score = run_score_0_100:
    V(t)    the protocol s7 run
    B_k(t)  the highest score among k of the new baseline runs, averaged over the ways to choose the k seeds. The
            choice uses the judge's own score with hindsight: no rule that picks one of the k runs can score higher.
    D_k     mean over tasks of V(t) - B_k(t), with a 95% percentile bootstrap over tasks (10,000, default_rng(0))
Two readings. "missing_as_0" (primary): a run without a score counts as 0, on both sides. "scored": only runs with a
score; for a given k a task is dropped when a choice of k seeds holds no scored run, or when V(t) has no score.

Registered readings:
    prediction 1  at the largest k = N, primary reading: the interval of D_N above 0 -> the baseline with r_N times the budget and
        a perfect selector does not reach one protocol run; else -> sampling recovers the gain under this judge
    budget ratio r_k = k x (mean calls, prompt tokens, output tokens of the new baseline runs) / (the same of
        protocol s7); below 0.95 by prompt tokens the result is stated for "r_N times the budget", not "equal budget";
        the gain of each further run, B_k - B_(k-1), is descriptive
    seed means, descriptive: the mean of each baseline seed, the SD of the seed means, new seeds minus s0 scored again
    judge drift: baseline s0 now minus its earlier score, paired by task; |mean| > 2 -> scores of the two
        sessions are not mixed, and the reference (protocol s1, s2 of the earlier session minus B_N) is not reported
    descriptive: B_(N+1) with s0 among the baseline runs; the mean hidden target of each group

Where the files are, from environment variables (a relative path is taken from the current directory):
    READOUT_EVALS_ROOT    the judges' score folders: <root>/<judge>/<system>/<task>/s<seed>/final/ with
                          final_scoring_result.json, and a marker file s<seed>.done beside each scored run
                          (default: evals)
    READOUT_RUNS_ROOT     the run folders: <root>/<system>/<task>/s<seed>/run_receipt.json (default: runs)
    READOUT_TASK_LISTS    the folder that holds heldout_tasks.txt, one task per line (default: tasks)

    python3 equal_budget_four_runs.py --seeds 11,12,13,14 --counts-dir DIR [--json-out FILE] [--aggregates-out FILE]
    python3 equal_budget_four_runs.py --selftest

--counts-dir holds counts_baseline_s<seed>.json for every new seed and counts_protocol_s7.json, as
`phase_cost.py count` writes them. --json-out gets every per-task value (held-out: it stays out of the repository);
--aggregates-out gets aggregates only (no task name, no per-task value).

Output: sources/equal_budget_four_runs.json.
"""
import argparse
import itertools
import json
import os
import sys

EVALS = os.path.abspath(os.environ.get("READOUT_EVALS_ROOT", "evals"))
RUNS = os.path.abspath(os.environ.get("READOUT_RUNS_ROOT", "runs"))
TASK_LISTS = os.path.abspath(os.environ.get("READOUT_TASK_LISTS", "tasks"))
LABEL = "sonnet_first_session"
LABEL_EARLIER = "sonnet_first_scoring"
BASE, PROTOCOL, PROTOCOL_SEED, OLD_SEED = "baseline", "protocol", "s7", "s0"
PROTOCOL_SEEDS_EARLIER = ("s1", "s2")
RESAMPLES = 10000
DRIFT_LIMIT = 2.0
BUDGET_FLOOR = 0.95
MEASURES = ("calls_total", "prompt_tokens", "output_tokens")
READINGS = ("missing_as_0", "scored")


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


def readout(np, tasks, new_seeds, score, hidden, counts):
    """score(label, arm, task, seed) and hidden(...) give a number or None. counts: {(arm, seed): {task: measures}}."""
    rng = np.random.default_rng(0)
    n = len(new_seeds)
    new = [[score(LABEL, BASE, t, s) for s in new_seeds] for t in tasks]
    old_now = [score(LABEL, BASE, t, OLD_SEED) for t in tasks]
    old_earlier = [score(LABEL_EARLIER, BASE, t, OLD_SEED) for t in tasks]
    protocol = [score(LABEL, PROTOCOL, t, PROTOCOL_SEED) for t in tasks]
    out = {"tasks": len(tasks), "new_seeds": list(new_seeds), "resamples": RESAMPLES, "runs": {}, "readings": {}}
    out["runs"] = {
        "new_baseline": {"runs": n * len(tasks), "scored": sum(v is not None for row in new for v in row)},
        "baseline_main_run_again": {"runs": len(tasks), "scored": sum(v is not None for v in old_now)},
        "protocol_third_seed": {"runs": len(tasks), "scored": sum(v is not None for v in protocol)},
    }

    # budget: the budget of k baseline runs against one protocol run
    budget = None
    if counts is not None:
        def mean_measure(keys, measure):
            values = [counts[key][t][measure] for key in keys for t in tasks if t in counts[key]]
            return sum(values) / len(values), len(values)

        new_keys = [(BASE, s) for s in new_seeds]
        budget = {"new_baseline_run": {}, "protocol_run": {}, "ratio_by_k": {}}
        for measure in MEASURES:
            budget["new_baseline_run"][measure], budget["new_baseline_run"]["runs"] = mean_measure(new_keys, measure)
            budget["protocol_run"][measure], budget["protocol_run"]["runs"] = mean_measure([(PROTOCOL, PROTOCOL_SEED)], measure)
        for k in range(1, n + 2):
            budget["ratio_by_k"][str(k)] = {
                measure: k * budget["new_baseline_run"][measure] / budget["protocol_run"][measure] for measure in MEASURES
            }
        out["budget"] = budget

    for reading in READINGS:
        v = [one_side(x, reading) for x in protocol]
        block = {"protocol_one_run": mean_of(v), "baseline_best_of_k": {}, "difference_by_k": {}, "gain_of_each_further_run": {}}
        previous = None
        for k in range(1, n + 1):
            b = [best_of_k(row, k, reading) for row in new]
            block["baseline_best_of_k"][str(k)] = mean_of(b)
            block["difference_by_k"][str(k)] = paired(np, rng, v, b)
            if previous is not None:
                block["gain_of_each_further_run"][str(k)] = paired(np, rng, b, previous)
            previous = b
        # s0 (of the earlier runs, scored again in this session) among the baseline runs
        with_old = [best_of_k(row + [old_now[i]], n + 1, reading) for i, row in enumerate(new)]
        block["with_main_run"] = {"baseline_best_of_k": mean_of(with_old), "difference": paired(np, rng, v, with_old)}
        out["readings"][reading] = block

    primary = out["readings"]["missing_as_0"]["difference_by_k"][str(n)]
    r1 = {"k": n, "difference": primary}
    if primary.get("tasks", 0) == 0:
        r1["verdict"] = "not read"
    elif primary["interval"][0] > 0:
        r1["verdict"] = "the interval lies above 0: the baseline's best of %d does not reach one protocol run" % n
    else:
        r1["verdict"] = "the interval includes 0 or lies below it: sampling recovers the gain under this judge"
    if budget is not None:
        ratio = budget["ratio_by_k"][str(n)]["prompt_tokens"]
        r1["budget_ratio_prompt_tokens"] = ratio
        r1["budget_wording"] = "equal budget" if ratio >= BUDGET_FLOOR else "%.2f times the budget" % ratio
    out["prediction_1"] = r1

    # seed means: seed means of the baseline (missing as 0, and over scored runs), their SD, new seeds minus s0 scored again
    seed_means = [sum(0.0 if row[j] is None else row[j] for row in new) / len(tasks) for j in range(n)]
    seed_means_scored = [mean_of([row[j] for row in new])["mean"] for j in range(n)]
    new_task_mean = [mean_of(row)["mean"] for row in new]
    out["seed_means"] = {
        "seed_means_missing_as_0": seed_means,
        "seed_means_scored": seed_means_scored,
        "sd_of_seed_means_missing_as_0": float(np.std(seed_means, ddof=1)) if n > 1 else None,
        "main_run_again": mean_of(old_now),
        "new_seeds_minus_main_run_again": paired(np, rng, new_task_mean, old_now),
    }

    # judge drift: judge drift on the anchor scored in both sessions
    drift = paired(np, rng, old_now, old_earlier)
    mixed = drift.get("tasks", 0) > 0 and abs(drift["mean"]) <= DRIFT_LIMIT
    out["judge_drift"] = {"main_run_now_minus_earlier_scoring": drift, "limit": DRIFT_LIMIT, "sessions_may_be_mixed": mixed}
    if mixed:
        both = [mean_of([score(LABEL_EARLIER, PROTOCOL, t, s) for s in PROTOCOL_SEEDS_EARLIER])["mean"] for t in tasks]
        best = [best_of_k(row, n, "scored") for row in new]
        out["judge_drift"]["reference_earlier_scoring_minus_best_of_n"] = paired(np, rng, both, best)

    # hidden target, means over scored runs
    out["hidden_target"] = {
        "new_baseline": mean_of([hidden(LABEL, BASE, t, s) for t in tasks for s in new_seeds]),
        "baseline_main_run_again": mean_of([hidden(LABEL, BASE, t, OLD_SEED) for t in tasks]),
        "protocol_third_seed": mean_of([hidden(LABEL, PROTOCOL, t, PROTOCOL_SEED) for t in tasks]),
    }
    per_task = {"tasks": tasks, "new": new, "main_run_again": old_now, "main_run_earlier_scoring": old_earlier, "protocol_third_seed": protocol}
    return out, per_task


def show(out):
    n = len(out["new_seeds"])
    print("equal_budget_four_runs | judge folder %s | %d held-out tasks | new baseline seeds %s" % (LABEL, out["tasks"], " ".join(out["new_seeds"])))
    for name, block in out["runs"].items():
        print("  runs %-18s %3d, with a score %3d" % (name, block["runs"], block["scored"]))
    if "run_status" in out:
        print("  receipts of the new baseline runs: %s" % json.dumps(out["run_status"], sort_keys=True))
    if "budget" in out:
        b = out["budget"]
        print("-- budget: a new baseline run %.1f calls, %.2f M prompt tokens, %.1f k output tokens; a protocol run %.1f, %.2f M, %.1f k" % (
            b["new_baseline_run"]["calls_total"], b["new_baseline_run"]["prompt_tokens"] / 1e6, b["new_baseline_run"]["output_tokens"] / 1e3,
            b["protocol_run"]["calls_total"], b["protocol_run"]["prompt_tokens"] / 1e6, b["protocol_run"]["output_tokens"] / 1e3))
        for k in range(1, n + 2):
            r = b["ratio_by_k"][str(k)]
            print("   k=%d: %.2f of the calls, %.2f of the prompt tokens, %.2f of the output tokens" % (k, r["calls_total"], r["prompt_tokens"], r["output_tokens"]))
    for reading in READINGS:
        block = out["readings"][reading]
        print("-- reading %s: one protocol run %s (%d tasks)" % (reading, fmt(block["protocol_one_run"]["mean"]), block["protocol_one_run"]["tasks"]))
        for k in range(1, n + 1):
            d = block["difference_by_k"][str(k)]
            g = block["gain_of_each_further_run"].get(str(k))
            print("   k=%d: baseline best of k %s | protocol - best of k %s%s" % (
                k, fmt(block["baseline_best_of_k"][str(k)]["mean"]), ci(d), "" if g is None else " | gain of run %d %s" % (k, ci(g))))
        w = block["with_main_run"]
        print("   with s0 (k=%d): best %s | protocol - best %s" % (n + 1, fmt(w["baseline_best_of_k"]["mean"]), ci(w["difference"])))
    r1 = out["prediction_1"]
    print("-- prediction 1 (primary, k=%d): %s -> %s%s" % (r1["k"], ci(r1["difference"]), r1["verdict"], "" if "budget_wording" not in r1 else " [%s]" % r1["budget_wording"]))
    r3 = out["seed_means"]
    print("-- seed means: baseline seed means (missing as 0) %s; SD %s; s0 again %s; new seeds - s0 again %s" % (
        " ".join(fmt(x) for x in r3["seed_means_missing_as_0"]), fmt(r3["sd_of_seed_means_missing_as_0"]), fmt(r3["main_run_again"]["mean"]), ci(r3["new_seeds_minus_main_run_again"])))
    r4 = out["judge_drift"]
    print("-- judge drift: s0 now - earlier scoring %s; limit %.1f; sessions may be mixed: %s" % (ci(r4["main_run_now_minus_earlier_scoring"]), r4["limit"], r4["sessions_may_be_mixed"]))
    if "reference_earlier_scoring_minus_best_of_n" in r4:
        print("   reference: protocol s1, s2 of the earlier scoring - best of %d (scored) %s" % (n, ci(r4["reference_earlier_scoring_minus_best_of_n"])))
    h = out["hidden_target"]
    print("-- hidden target (means over scored runs): new baseline %s, s0 again %s, protocol s7 %s" % (
        fmt(h["new_baseline"]["mean"]), fmt(h["baseline_main_run_again"]["mean"]), fmt(h["protocol_third_seed"]["mean"])))


def fmt(v):
    return "  -  " if v is None else "%.2f" % v


def ci(d):
    if not d.get("tasks"):
        return "not read"
    return "%+.2f [%+.2f, %+.2f] (%d tasks, %d up, %d down)" % (d["mean"], d["interval"][0], d["interval"][1], d["tasks"], d["tasks_above_0"], d["tasks_below_0"])


def selftest():
    import numpy as np

    assert best_of_k([10.0, 30.0, 20.0], 1, "scored") == 20.0
    assert best_of_k([10.0, 30.0, 20.0], 2, "scored") == (30.0 + 20.0 + 30.0) / 3
    assert best_of_k([10.0, 30.0, 20.0], 3, "scored") == 30.0
    assert best_of_k([10.0, None, 20.0], 1, "missing_as_0") == 10.0
    assert best_of_k([10.0, None, 20.0], 1, "scored") is None  # the choice of the unscored run alone holds no score
    assert best_of_k([10.0, None, 20.0], 2, "scored") == (10.0 + 20.0 + 20.0) / 3
    assert best_of_k([None, None, 20.0], 2, "scored") is None
    assert best_of_k([None, None, 20.0], 2, "missing_as_0") == (0.0 + 20.0 + 20.0) / 3
    tasks = ["t%d" % i for i in range(6)]
    seeds = ["s11", "s12", "s13"]
    table = {}
    for i, t in enumerate(tasks):
        for j, s in enumerate(seeds):
            table[(LABEL, BASE, t, s)] = 50.0 + i + 3 * j
        table[(LABEL, BASE, t, OLD_SEED)] = 51.0 + i
        table[(LABEL_EARLIER, BASE, t, OLD_SEED)] = 50.0 + i
        table[(LABEL, PROTOCOL, t, PROTOCOL_SEED)] = 70.0 + i
        for s in PROTOCOL_SEEDS_EARLIER:
            table[(LABEL_EARLIER, PROTOCOL, t, s)] = 71.0 + i
    del table[(LABEL, BASE, "t0", "s13")]
    counts = {(BASE, s): {t: {"calls_total": 30, "prompt_tokens": 2e6, "output_tokens": 2e4} for t in tasks} for s in seeds}
    counts[(PROTOCOL, PROTOCOL_SEED)] = {t: {"calls_total": 210, "prompt_tokens": 14e6, "output_tokens": 16e4} for t in tasks}
    out, per_task = readout(np, tasks, seeds, lambda *key: table.get(key), lambda *key: 1.0 if key in table else None, counts)
    primary, scored = out["readings"]["missing_as_0"], out["readings"]["scored"]
    # best of 3 with every run scored is 56 + i; task t0 has 50, 53 and a missing run: 53 in both readings
    assert abs(primary["baseline_best_of_k"]["3"]["mean"] - (53.0 + sum(56.0 + i for i in range(1, 6))) / 6) < 1e-9
    assert abs(primary["difference_by_k"]["3"]["mean"] - (17.0 + 14.0 * 5) / 6) < 1e-9
    assert scored["difference_by_k"]["3"]["tasks"] == 6 and scored["difference_by_k"]["1"]["tasks"] == 5
    assert abs(primary["baseline_best_of_k"]["1"]["mean"] - ((50.0 + 53.0 + 0.0) / 3 + sum(53.0 + i for i in range(1, 6))) / 6) < 1e-9
    assert out["prediction_1"]["verdict"].startswith("the interval lies above 0")
    assert abs(out["budget"]["ratio_by_k"]["3"]["prompt_tokens"] - 6.0 / 14.0) < 1e-12 and out["prediction_1"]["budget_wording"] == "0.43 times the budget"
    assert abs(out["judge_drift"]["main_run_now_minus_earlier_scoring"]["mean"] - 1.0) < 1e-9 and out["judge_drift"]["sessions_may_be_mixed"]
    assert out["judge_drift"]["reference_earlier_scoring_minus_best_of_n"]["tasks"] == 6
    assert out["runs"]["new_baseline"] == {"runs": 18, "scored": 17}
    assert abs(primary["with_main_run"]["baseline_best_of_k"]["mean"] - (53.0 + sum(56.0 + i for i in range(1, 6))) / 6) < 1e-9
    lost = dict(table)
    for t in tasks:
        lost[(LABEL, PROTOCOL, t, PROTOCOL_SEED)] = 55.0
    out2, _ = readout(np, tasks, seeds, lambda *key: lost.get(key), lambda *key: None, None)
    assert out2["prediction_1"]["verdict"].startswith("the interval includes 0") and "budget" not in out2
    show(out)
    assert "t0" not in json.dumps(out)
    print("SELFTEST OK")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds")
    ap.add_argument("--counts-dir")
    ap.add_argument("--json-out")
    ap.add_argument("--aggregates-out")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    if args.selftest:
        return selftest()
    import numpy as np

    new_seeds = ["s%d" % int(x) for x in args.seeds.split(",")]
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

    counts = None
    if args.counts_dir:
        counts = {}
        for arm, seed in [(BASE, s) for s in new_seeds] + [(PROTOCOL, PROTOCOL_SEED)]:
            with open(os.path.join(args.counts_dir, "counts_%s_%s.json" % (arm, seed)), encoding="utf-8") as f:
                counts[(arm, seed)] = json.load(f)["runs"]
    out, per_task = readout(np, tasks, new_seeds, score, hidden, counts)
    status = {}
    for t in tasks:
        for s in new_seeds:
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

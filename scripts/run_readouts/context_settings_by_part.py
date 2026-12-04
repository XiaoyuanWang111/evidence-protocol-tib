#!/usr/bin/python3
"""The change of each part of the official judge's score between the two context settings, by system, over the 32
held-out tasks. Read-only; held-out aggregates only. A descriptive reading: it was not registered.

The main readings ran the baseline and the protocol with a context of 262,144 tokens and an output limit of 32,768
(sources/heldout_official_scores.json); the runs at the paper's settings ran them with a context of 32,768 tokens and
an output limit of 8,192 (sources/scores_at_the_paper_settings.json). For each system and each part of the score
    run score             run_score_0_100
    quality               top_discovery_quality_0_80
    hidden target         hidden_target_recovery_0_10
    yield less penalty    the run score minus quality minus the hidden target
the script gives the mean over the 32 tasks at each setting and the change, the paper's settings minus the main
readings, paired by task; the protocol's change minus the baseline's, paired by task; and the protocol minus the
baseline in the hidden target at each setting. In the main readings the protocol's value of a task is the mean of its
two runs there, as in heldout_official_scores.py. The score files of the main readings keep only the run score,
quality and the hidden target, so the yield less the penalty is the run score minus the other two at both settings;
at the paper's settings, whose files keep every part, the script checks that the run score equals quality + hidden
target + yield - penalty for every run.

The route, an optional reading: at the paper's settings the agent reached the network only through a route that let
through requests to the literature databases and refused every other host. With READOUT_ROUTE_LOGS the script reads
the route's logs and gives, per system, the runs whose own requests met the route (every request not marked
tolerated; tolerated marks OpenScience's own requests at its start, to its model catalogue and a package registry),
split into the runs with a refused request to the package index (pypi.org), those with an allowed request (the
literature databases) and those with another refused request, with every overlap; the runs with refused start-up
requests; and the change of the run score, quality and the hidden target, the paper's settings minus the main
readings, over the tasks whose run of that system made no such request and over those whose run did, each with its
own bootstrap over the tasks of the subset. A subset reading is withheld when the subset holds fewer than 4 tasks or
leaves out 1 to 3, where it would come near to giving single tasks' values. Without READOUT_ROUTE_LOGS the block
reads "not read".

Intervals: 95% percentile bootstrap over tasks on the per-task differences, 10,000 task resamples, numpy
default_rng(0), 2.5 and 97.5 percentiles; SE = SD over tasks / sqrt(32); tasks up and tasks down count the tasks
whose difference is above or below 0.

Checks, each to 1e-9; the script writes nothing if one fails: every run at the paper's settings keeps the sum above;
each system's means equal sources/heldout_official_scores.json (main readings) and
sources/scores_at_the_paper_settings.json (the paper's settings); the run-score changes equal that file's comparison
with the runs of the main readings (earlier_runs); the protocol minus the baseline in the hidden target equals both
files' paired readings; and, with the route's logs, every request names one of the 64 scored runs and each system's
allowed requests and hosts answered and refused equal that file's literature requests.

Held-out rule: the script prints and writes aggregates only (means, intervals, standard errors, counts). No task name
and no per-task or per-run value is printed or written. It reads numeric fields of final_scoring_result.json and, from
the route's logs, the run, host, decision and tolerated fields of each request; no host is written.

Where the files are, from environment variables (a relative path is taken from the current directory):
    READOUT_MAIN_SCORES    the official judge's score folders of the main readings:
                           <root>/<system>/<task>/s<seed>/final/final_scoring_result.json, with the baseline's run
                           in s0 and the protocol's two runs in s1 and s2 (default: evals/official)
    READOUT_PAPER_SCORES   the same at the paper's settings, one run per task and system: the run folder s<seed> that
                           has a marker file s<seed>.done beside it, exactly one per task and system
                           (default: evals_at_the_paper_settings/official)
    READOUT_TASK_LISTS     the folder that holds dev_tasks.txt, one task per line (default: tasks)
    READOUT_SOURCES        the folder of the two readout files checked against (default: sources/ of this
                           repository)
    READOUT_ROUTE_LOGS     optional: a folder of the route's logs at the paper's settings, *.jsonl, one request a
                           line with run ("<system> <task> <seed>", or "check" for the route's own checks, which are
                           skipped), host, decision (allowed or refused) and tolerated; a line that is not JSON or
                           has no decision is skipped
The tasks are those at the paper's settings: 32 tasks, the same for both systems, none of them a development task.

    python3 context_settings_by_part.py /abs/out.json

Output: sources/context_settings_by_part.json.
"""

import glob
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MAIN = os.path.abspath(os.environ.get("READOUT_MAIN_SCORES", os.path.join("evals", "official")))
PAPER = os.path.abspath(os.environ.get("READOUT_PAPER_SCORES", os.path.join("evals_at_the_paper_settings", "official")))
TASK_LISTS = os.path.abspath(os.environ.get("READOUT_TASK_LISTS", "tasks"))
ROUTE = os.environ.get("READOUT_ROUTE_LOGS")
SOURCES = os.path.abspath(
    os.environ.get("READOUT_SOURCES", os.path.join(os.path.dirname(os.path.dirname(HERE)), "sources"))
)
N_TASKS = 32
SYSTEMS = ("baseline", "protocol")
MAIN_RUNS = {"baseline": ("s0",), "protocol": ("s1", "s2")}
SETTINGS = ("main_readings", "paper_settings")
PARTS = ("run_score", "quality", "hidden_target", "yield_less_penalty")
KEYS = {
    "run_score": "run_score_0_100",
    "quality": "top_discovery_quality_0_80",
    "hidden_target": "hidden_target_recovery_0_10",
    "yield": "yield_bonus_0_10",
    "penalty": "deterministic_false_claim_penalty_0_10",
}
TOLERANCE = 1e-9
PACKAGE_INDEX = "pypi.org"
# the kinds of a run's own requests, and every combination of them
KINDS = ("package_index", "allowed", "another_refused")
COMBINATIONS = {
    "package_index_only": {"package_index"},
    "allowed_only": {"allowed"},
    "another_refused_only": {"another_refused"},
    "package_index_and_allowed": {"package_index", "allowed"},
    "package_index_and_another_refused": {"package_index", "another_refused"},
    "allowed_and_another_refused": {"allowed", "another_refused"},
    "all_three": set(KINDS),
}


def read_run(folder, names):
    """The named parts of one scored run, or None where its score file is missing or unreadable."""
    try:
        with open(os.path.join(folder, "final", "final_scoring_result.json"), encoding="utf-8") as f:
            run = json.load(f)["run_results"][0]["run"]
        return {n: float(run[KEYS[n]]) for n in names}
    except (OSError, KeyError, IndexError, TypeError, ValueError):
        return None


def marked_run(task_folder):
    """The one run folder s<seed> of a task at the paper's settings that has its marker s<seed>.done beside it."""
    marked = [m[: -len(".done")] for m in sorted(glob.glob(os.path.join(task_folder, "s*.done")))]
    marked = [m for m in marked if os.path.isdir(m)]
    return marked[0] if len(marked) == 1 else None


def boot(d):
    rng = np.random.default_rng(0)
    m = d[rng.integers(0, len(d), size=(10000, len(d)))].mean(axis=1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def se(d):
    return float(d.std(ddof=1) / math.sqrt(len(d)))


def paired(d):
    m, lo, hi = boot(d)
    return {
        "mean": m,
        "lower_end": lo,
        "upper_end": hi,
        "standard_error": se(d),
        "tasks_up": int((d > TOLERANCE).sum()),
        "tasks_down": int((d < -TOLERANCE).sum()),
    }


def shown(c):
    ends = f"[{c['lower_end']:+.2f}, {c['upper_end']:+.2f}]"
    return f"{c['mean']:+.2f} {ends} (SE {c['standard_error']:.2f}; up {c['tasks_up']}, down {c['tasks_down']})"


def inside(path, roots):
    """Whether a path lies in one of the score folders, by its own name or through a link."""
    paths = {os.path.abspath(path), os.path.realpath(path)}
    folders = {f for r in roots for f in (os.path.abspath(r), os.path.realpath(r))}
    return any(os.path.commonpath([p, f]) == f for p in paths for f in folders)


def read_route(folder, tasks, runs):
    """The route's requests by run: {(system, task): [(host, decision, tolerated)]}, and the request lines that name
    no scored run."""
    names = {(s, t): os.path.basename(r) for s in SYSTEMS for t, r in zip(tasks, runs[s], strict=True)}
    requests, unmatched = {key: [] for key in names}, 0
    for path in sorted(glob.glob(os.path.join(folder, "*.jsonl"))):
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(d, dict) or "decision" not in d:
                    continue
                words = str(d.get("run", "")).split()
                if words[:1] == ["check"]:
                    continue
                key = tuple(words[:2])
                if len(words) != 3 or key not in names or names[key] not in (words[2], "s" + words[2]):
                    unmatched += 1
                    continue
                requests[key].append((d.get("host"), d["decision"], d.get("tolerated") is True))
    return requests, unmatched


def route_kinds(own):
    """The kinds of a run's own requests."""
    kinds = set()
    for host, decision, _ in own:
        if decision == "allowed":
            kinds.add("allowed")
        elif host == PACKAGE_INDEX:
            kinds.add("package_index")
        else:
            kinds.add("another_refused")
    return kinds


def subset_change(change, chosen):
    """The paired change of the run score, quality and the hidden target over a subset of the tasks, each with its own
    bootstrap over the subset; withheld when it would come near to giving single tasks' values."""
    n = int(chosen.sum())
    if n < 4 or len(chosen) - n in (1, 2, 3):
        return {"tasks": n, "reading": "withheld"}
    return {"tasks": n, **{p: paired(change[p][chosen]) for p in ("run_score", "quality", "hidden_target")}}


def with_parts(rows):
    """Per-task arrays of the four parts from per-task dicts of the run score, quality and the hidden target."""
    a = {n: np.array([r[n] for r in rows]) for n in ("run_score", "quality", "hidden_target")}
    a["yield_less_penalty"] = a["run_score"] - a["quality"] - a["hidden_target"]
    return a


def main(argv):
    if len(argv) != 1 or not os.path.isabs(argv[0]) or inside(argv[0], (MAIN, PAPER)):
        print("usage: context_settings_by_part.py /abs/out.json (outside the score folders)")
        return 2
    with open(os.path.join(TASK_LISTS, "dev_tasks.txt"), encoding="utf-8") as f:
        dev = {x.strip() for x in f if x.strip()}
    found = {}
    for s in SYSTEMS:
        folder = os.path.join(PAPER, s)
        found[s] = sorted(t for t in os.listdir(folder) if os.path.isdir(os.path.join(folder, t)))
    tasks = found["protocol"]
    if len(tasks) != N_TASKS or found["baseline"] != tasks or any(t in dev for t in tasks):
        print(f"REFUSED: the paper's settings do not hold the same {N_TASKS} held-out tasks for both systems")
        return 2
    # the paper's settings: the one marked run of each task and system
    runs = {s: [marked_run(os.path.join(PAPER, s, t)) for t in tasks] for s in SYSTEMS}
    unmarked = sum(r is None for s in SYSTEMS for r in runs[s])
    if unmarked:
        print(f"REFUSED: {unmarked} of {2 * N_TASKS} task folders at the paper's settings lack exactly one marked run")
        return 2
    paper_rows = {s: [read_run(r, tuple(KEYS)) for r in runs[s]] for s in SYSTEMS}
    unread = sum(r is None for s in SYSTEMS for r in paper_rows[s])
    # the main readings: the baseline's run and the mean of the protocol's two runs
    main_rows, missing = {}, 0
    for s in SYSTEMS:
        main_rows[s] = []
        for t in tasks:
            three = ("run_score", "quality", "hidden_target")
            both = [read_run(os.path.join(MAIN, s, t, seed), three) for seed in MAIN_RUNS[s]]
            missing += sum(r is None for r in both)
            main_rows[s].append(None if None in both else {n: sum(r[n] for r in both) / len(both) for n in three})
    print(f"held-out tasks {len(tasks)} | missing scores: paper's settings {unread}, main readings {missing}")
    if unread or missing:
        print("NOT READ: missing scores")
        return 3
    sums = [
        abs(r["run_score"] - (r["quality"] + r["hidden_target"] + r["yield"] - r["penalty"]))
        for s in SYSTEMS
        for r in paper_rows[s]
    ]
    largest = max(sums)
    print(
        f"== the paper's settings: run score = quality + hidden target + yield - penalty within {TOLERANCE:g} for "
        f"{sum(x <= TOLERANCE for x in sums)} of {len(sums)} runs (largest difference {largest:.3g})"
    )

    A = {"main_readings": {s: with_parts(main_rows[s]) for s in SYSTEMS}}
    A["paper_settings"] = {s: with_parts(paper_rows[s]) for s in SYSTEMS}
    out = {
        "about": (
            "The change of each part of the official judge's score between the two context settings, by system, on "
            "the 32 held-out tasks: the main readings (a context of 262,144 tokens, an output limit of 32,768) and "
            "the paper's settings (32,768 and 8,192). A descriptive reading, not registered. systems gives, for each "
            "system and part, the mean over the tasks at each setting and paper_settings_minus_main_readings, the "
            "paired change by task; protocol_change_minus_baseline_change gives the protocol's change minus the "
            "baseline's, paired by task; protocol_minus_baseline gives the protocol minus the baseline in the hidden "
            "target at each setting. In the main readings the protocol's value of a task is the mean of its two "
            "runs. yield_less_penalty is the run score minus quality minus the hidden target at both settings, since "
            "the main readings' score files keep only those three parts; at the paper's settings the run score "
            "equals quality + hidden target + yield - penalty for every run (check). route gives, from the logs of the "
            "route through which the runs at the paper's settings reached the network, per system: the runs with "
            "refused start-up requests (OpenScience's own requests at its start, to its model catalogue and a package "
            "registry); the runs whose own requests met the route, split into those with a refused request to the "
            "package index, with an allowed request (the literature databases) and with another refused request, "
            "with every overlap (runs_by_kind); the allowed requests and the hosts answered and refused, without "
            "naming a host; and the paired change of the run score, quality and the hidden target over the tasks whose "
            "run of that system made none of its own requests and over those whose run made some, each with its own "
            "bootstrap over the tasks of the subset. No task, run or per-task value is included: only aggregates."
        ),
        "tasks": len(tasks),
        "judge": "official",
        "settings": {
            "main_readings": {"context_limit_tokens": 262144, "output_limit_tokens": 32768},
            "paper_settings": {"context_limit_tokens": 32768, "output_limit_tokens": 8192},
        },
        "method": (
            "per-task paired differences; mean over tasks; 95% percentile bootstrap over tasks, 10,000 resamples, "
            "numpy default_rng(0), 2.5 and 97.5 percentiles; SE = SD over tasks / sqrt(32); the protocol's two runs "
            "of the main readings averaged per task first"
        ),
        "systems": {},
        "protocol_change_minus_baseline_change": {},
        "protocol_minus_baseline": {"hidden_target": {}},
        "check": {
            "parts_sum_to_the_run_score_at_the_paper_settings": {
                "runs": len(sums),
                "runs_within_tolerance": sum(x <= TOLERANCE for x in sums),
                "largest_difference": largest,
            },
        },
    }
    change = {s: {p: A["paper_settings"][s][p] - A["main_readings"][s][p] for p in PARTS} for s in SYSTEMS}
    print("== each system and part: mean in the main readings -> at the paper's settings; change, paired by task")
    for s in SYSTEMS:
        out["systems"][s] = {}
        for p in PARTS:
            out["systems"][s][p] = {
                "main_readings": {"mean": float(A["main_readings"][s][p].mean())},
                "paper_settings": {"mean": float(A["paper_settings"][s][p].mean())},
                "paper_settings_minus_main_readings": paired(change[s][p]),
            }
            c = out["systems"][s][p]
            print(
                f"   {s:<8s} {p:<18s} {c['main_readings']['mean']:.2f} -> {c['paper_settings']['mean']:.2f}; "
                f"change {shown(c['paper_settings_minus_main_readings'])}"
            )
    print("== the protocol's change minus the baseline's, paired by task")
    for p in PARTS:
        out["protocol_change_minus_baseline_change"][p] = paired(change["protocol"][p] - change["baseline"][p])
        print(f"   {p:<18s} {shown(out['protocol_change_minus_baseline_change'][p])}")
    print("== the protocol minus the baseline in the hidden target, paired by task")
    for g in SETTINGS:
        d = A[g]["protocol"]["hidden_target"] - A[g]["baseline"]["hidden_target"]
        out["protocol_minus_baseline"]["hidden_target"][g] = paired(d)
        print(f"   {g:<18s} {shown(out['protocol_minus_baseline']['hidden_target'][g])}")

    # the route, at the paper's settings
    if ROUTE is None:
        out["route"] = "not read"
        print("== the route: not read (no READOUT_ROUTE_LOGS)")
    else:
        requests, unmatched = read_route(os.path.abspath(ROUTE), tasks, runs)
        if unmatched:
            print(f"REFUSED: {unmatched} request lines of the route's logs name no scored run at the paper's settings")
            return 2
        out["route"] = {}
        print("== the route: runs whose own requests met it, and the change over the tasks whose run made none or some")
        for s in SYSTEMS:
            own = [[q for q in requests[(s, t)] if not q[2]] for t in tasks]
            start = [[q for q in requests[(s, t)] if q[2]] for t in tasks]
            kinds = [route_kinds(o) for o in own]
            met = np.array([bool(o) for o in own])
            block = {
                "runs": len(tasks),
                "runs_with_refused_start_up_requests": sum(any(q[1] == "refused" for q in x) for x in start),
                "start_up_requests_not_refused": sum(q[1] != "refused" for x in start for q in x),
                "runs_whose_own_requests_met_the_route": int(met.sum()),
                "runs_with_a_refused_request_to_the_package_index": sum("package_index" in k for k in kinds),
                "runs_with_an_allowed_request": sum("allowed" in k for k in kinds),
                "runs_with_another_refused_request": sum("another_refused" in k for k in kinds),
                "runs_by_kind": {name: sum(k == c for k in kinds) for name, c in COMBINATIONS.items()},
                "allowed_requests": sum(q[1] == "allowed" for x in own for q in x),
                "hosts_answered": len({q[0] for x in own for q in x if q[1] == "allowed"}),
                "hosts_refused": len({q[0] for t in tasks for q in requests[(s, t)] if q[1] == "refused"}),
                "tasks_whose_run_made_none": subset_change(change[s], ~met),
                "tasks_whose_run_made_some": subset_change(change[s], met),
            }
            out["route"][s] = block
            print(
                f"   {s:<8s} runs {block['runs']}, with refused start-up requests "
                f"{block['runs_with_refused_start_up_requests']} (start-up requests not refused "
                f"{block['start_up_requests_not_refused']}); own requests met the route in "
                f"{block['runs_whose_own_requests_met_the_route']}: package index refused "
                f"{block['runs_with_a_refused_request_to_the_package_index']}, allowed "
                f"{block['runs_with_an_allowed_request']}, another refused {block['runs_with_another_refused_request']}"
            )
            print(f"            by kind {json.dumps(block['runs_by_kind'])}")
            for name in ("tasks_whose_run_made_none", "tasks_whose_run_made_some"):
                c = block[name]
                line = (
                    "withheld"
                    if "reading" in c
                    else " | ".join(f"{p} {shown(c[p])}" for p in ("run_score", "quality", "hidden_target"))
                )
                print(f"            {name} ({c['tasks']}): {line}")

    # the checks against the published readouts
    with open(os.path.join(SOURCES, "heldout_official_scores.json"), encoding="utf-8") as f:
        held = json.load(f)
    with open(os.path.join(SOURCES, "scores_at_the_paper_settings.json"), encoding="utf-8") as f:
        paper = json.load(f)
    pairs = []  # (what, ours, published)
    for s, name in (("baseline", "baseline_seed_0"), ("protocol", "protocol_two_seeds")):
        h = held["systems"][name]
        published = {
            "run_score": h["score"]["mean"],
            "quality": h["quality"]["mean"],
            "hidden_target": h["hidden"]["mean"],
            "yield_less_penalty": h["yield"]["mean"] - h["penalty"]["mean"],
        }
        for p in PARTS:
            pairs.append((f"{s} {p}, main readings", out["systems"][s][p]["main_readings"]["mean"], published[p]))
        q = paper["systems"][s]
        published = {
            "run_score": q["run_score"]["mean"],
            "quality": q["quality"]["mean"],
            "hidden_target": q["hidden_target"]["mean"],
            "yield_less_penalty": q["yield"]["mean"] - q["penalty"]["mean"],
        }
        for p in PARTS:
            pairs.append((f"{s} {p}, paper's settings", out["systems"][s][p]["paper_settings"]["mean"], published[p]))
    for s in SYSTEMS:
        e, c = paper["earlier_runs"][f"{s}_minus_the_earlier_{s}"], out["systems"][s]["run_score"]
        for k in ("mean", "lower_end", "upper_end"):
            pairs.append((f"{s} run score change, {k}", c["paper_settings_minus_main_readings"][k], e[k]))
        pairs.append((f"{s} run score, main readings (earlier_mean)", c["main_readings"]["mean"], e["earlier_mean"]))
        pairs.append((f"{s} run score change, pairs", len(tasks), e["pairs"]))
    ours = out["protocol_minus_baseline"]["hidden_target"]
    h = held["paired"]["protocol_two_seeds_minus_baseline"]["hidden"]
    names = {"lower_end": "lo", "upper_end": "hi", "standard_error": "se"}
    for k in ("mean", "lower_end", "upper_end", "standard_error", "tasks_up", "tasks_down"):
        j = names.get(k, k)
        pairs.append((f"hidden target protocol - baseline, main readings, {k}", ours["main_readings"][k], h[j]))
    q = paper["protocol_minus_baseline"]["hidden_target"]
    for k in ("mean", "lower_end", "upper_end", "standard_error", "tasks_up", "tasks_down"):
        pairs.append((f"hidden target protocol - baseline, paper's settings, {k}", ours["paper_settings"][k], q[k]))
    if ROUTE is not None:
        for s in SYSTEMS:
            published = paper["runs"][s]["literature_requests"]
            for k, j in (
                ("allowed_requests", "allowed"),
                ("hosts_answered", "hosts_answered"),
                ("hosts_refused", "hosts_refused"),
            ):
                pairs.append((f"{s} route, {k}", out["route"][s][k], published[j]))
    off = [(what, a, b) for what, a, b in pairs if abs(a - b) > TOLERANCE]
    out["check"]["against_the_published_readouts"] = {"values_compared": len(pairs), "values_that_differ": len(off)}
    print(
        f"== checks against the published readouts: {len(pairs)} values compared, {len(off)} differ beyond {TOLERANCE:g}"
    )
    for what, a, b in off:
        print(f"   DIFFERS: {what}: {a:.6f} here, {b:.6f} published")
    if off or largest > TOLERANCE:
        print("NOT WRITTEN: a check failed")
        return 4
    with open(argv[0], "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1, sort_keys=True)
        f.write("\n")
    print("wrote", argv[0])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

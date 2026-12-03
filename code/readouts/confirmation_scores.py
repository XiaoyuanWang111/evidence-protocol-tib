#!/usr/bin/python3
"""confirmation_scores.py -- read-only: the score side of the held-out confirmation of the final system in real runs.

Runs: the 32 held-out tasks x two arms with one seed each (SEED), run side by side: the final system (arm `final`: the protocol whose kit writes the records line) and its control, the protocol (arm
`protocol`). Both are scored by the official judge (judge label `official`). Paired by task. The output of this
script in the repository is sources/confirmation_scores.{json,txt}.

HELD-OUT RULE: prints and writes aggregates only (counts, means, intervals, standard errors). No task name, no
per-task or per-run value. Reads numeric fields of final_scoring_result.json and three fields of run_receipt.json.

  python3 -I -B confirmation_scores.py [--json-out /abs/path.json]

Where the files are, from environment variables (a relative path is taken from the current directory):
  READOUT_RUNS_ROOT   the run trees, <root>/<arm>/<task>/<seed>/run_receipt.json (default: runs)
  READOUT_EVALS_ROOT  the scores, <root>/<judge label>/<arm>/<task>/<seed>/final/final_scoring_result.json, with
                      the marker <root>/<judge label>/<arm>/<task>/<seed>.done (default: evals)
  READOUT_TASK_LISTS  heldout_tasks.txt, the registered list of held-out tasks (sha256 checked), and dev_tasks.txt,
                      the development tasks (default: tasks)
--json-out must be an absolute path outside the evals root.

A run counts as completed when its run receipt says status "completed", not timed out, output validation passed; as
scored when its .done marker and final result exist under the official judge's label. Nothing is read while a
completed run of either arm has no score. Pairs = tasks whose two runs are both completed and scored.

Registered predictions, with the key of the JSON output and the label of the printed line:
  run_score_gain  "run-score gain": the mean of the paired run-score difference, final system - control, over the
      pairs is at least +2.5 and its 95% bootstrap lower bound is above 0 (10,000 task resamples, numpy
      default_rng(0), 2.5 and 97.5 percentiles)
  hidden_target_change  "hidden-target change": the mean of the paired hidden-target difference is within +-1.5
  runs_completed  "runs completed": at least 31 of 32 runs completed in each arm; with more than 2 tasks without a
      pair the reading is "incomplete", and the three other predictions are then not read
  final_minus_paper_best  "final system against the paper's best": the final system's run score minus the score
      that the benchmark paper reports for Claude Code, its best system, on the same task has a 95% lower bound
      of at least +15 (CC below: the paper's published per-task scores)
The records-line prediction of the same confirmation is read by records_check_heldout.py.
Described only: each arm's mean with its interval; the paired differences of the four other score components; tasks
up / down; runs with a penalty per arm; the control minus the paper's Claude Code; the control's run score minus its
mean over two earlier seeds on the same tasks (flagged when the absolute difference is above 4).
"""
import argparse
import hashlib
import json
import math
import os
import sys

import numpy as np

RUNS = os.path.abspath(os.environ.get("READOUT_RUNS_ROOT", "runs"))
EVALS = os.path.abspath(os.environ.get("READOUT_EVALS_ROOT", "evals"))
TASK_LISTS = os.path.abspath(os.environ.get("READOUT_TASK_LISTS", "tasks"))
W = os.path.join(EVALS, "official")
LIST = os.path.join(TASK_LISTS, "heldout_tasks.txt")
LIST_SHA = "ebad5beba809e22b7acb88de136ac28b61da4fd75eb0da33567ce40545f91eae"
NEW, CTL, SEED = "final", "protocol", "s7"
KEYS = (("score", "run_score_0_100"), ("quality", "top_discovery_quality_0_80"), ("hidden", "hidden_target_recovery_0_10"),
        ("yield", "yield_bonus_0_10"), ("penalty", "deterministic_false_claim_penalty_0_10"))
CC = {"Astronomy 01": 56.5, "Astronomy 02": 63.0, "Astronomy 03": 49.0, "Chemistry 01": 64.1, "Chemistry 02": 54.1, "Chemistry 03": 66.5,
      "EarthSci 01": 71.8, "EarthSci 02": 56.6, "EarthSci 03": 61.4, "EarthSci 04": 55.7, "Energy 01": 59.0, "Energy 02": 64.7,
      "Energy 03": 54.9, "Energy 04": 68.2, "Information 01": 61.7, "Information 02": 61.9, "Information 03": 53.4, "Information 04": 64.8,
      "Life 01": 72.9, "Life 02": 66.6, "Life 03": 56.2, "Life 04": 59.6, "Life 05": 58.1, "Material 01": 60.1, "Material 02": 65.3,
      "Material 03": 70.1, "Material 04": 64.4, "Math 01": 44.3, "Math 02": 63.6, "Math 03": 63.1, "Math 04": 59.0, "Neuro 01": 51.1,
      "Neuro 02": 58.0, "Neuro 03": 52.3, "Neuro 04": 64.3, "Physics 01": 55.0, "Physics 02": 57.4, "Physics 03": 63.8, "Physics 04": 55.3,
      "Physics 05": 62.9}


def key_of(t):
    dom, num = t.split("_")[:2]
    return "%s %s" % ({"EarthScience": "EarthSci"}.get(dom, dom), num)


def completed(arm, task, seed):
    try:
        with open(os.path.join(RUNS, arm, task, seed, "run_receipt.json"), encoding="utf-8") as f:
            r = json.load(f)
    except (OSError, ValueError):
        return False
    return isinstance(r, dict) and r.get("status") == "completed" and not r.get("timed_out") and r.get("output_validation_passed") is True


def load(arm, task, seed):
    base = os.path.join(W, arm, task, seed)
    if not os.path.exists(base + ".done"):
        return None
    try:
        with open(os.path.join(base, "final", "final_scoring_result.json"), encoding="utf-8") as f:
            run = json.load(f)["run_results"][0]["run"]
        return [float(run[n]) for _, n in KEYS]
    except (OSError, KeyError, IndexError, TypeError, ValueError):
        return None


def boot(d):
    rng = np.random.default_rng(0)
    m = d[rng.integers(0, len(d), size=(10000, len(d)))].mean(axis=1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def se(d):
    return float(d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 1 else float("nan")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args(argv)
    if a.json_out and (not os.path.isabs(a.json_out) or a.json_out.startswith(EVALS + os.sep)):
        print("refused: --json-out must be an absolute path outside evals/")
        return 2
    with open(LIST, "rb") as f:
        raw = f.read()
    if hashlib.sha256(raw).hexdigest() != LIST_SHA:
        print("refused: %s is not the registered held-out list" % LIST)
        return 2
    tasks = [x.strip() for x in raw.decode("utf-8").splitlines() if x.strip()]
    with open(os.path.join(TASK_LISTS, "dev_tasks.txt"), encoding="utf-8") as f:
        dev = {x.strip() for x in f if x.strip()}
    if len(tasks) != 32 or len(set(tasks)) != 32 or any(t in dev for t in tasks) or any(key_of(t) not in CC for t in tasks):
        print("refused: the list is not 32 distinct held-out tasks with a paper value")
        return 2
    comp = {arm: [completed(arm, t, SEED) for t in tasks] for arm in (NEW, CTL)}
    sc = {arm: [load(arm, t, SEED) for t in tasks] for arm in (NEW, CTL)}
    out = {"n_tasks": 32, "seed": SEED, "counts": {}}
    for arm in (NEW, CTL):
        nc = sum(comp[arm])
        ns = sum(1 for i in range(32) if comp[arm][i] and sc[arm][i] is not None)
        out["counts"][arm] = {"completed": nc, "completed_and_scored": ns}
        print("confirmation_scores | %s %s: completed %d of 32, of them officially scored %d" % (arm, SEED, nc, ns))
    waiting = sum(1 for arm in (NEW, CTL) for i in range(32) if comp[arm][i] and sc[arm][i] is None)
    if waiting:
        print("NOT READ: %d completed run(s) have no official score yet" % waiting)
        out["read"] = False
        return finish(a, out, 0)
    runs_completed = all(out["counts"][arm]["completed"] >= 31 for arm in (NEW, CTL))
    idx = [i for i in range(32) if all(comp[arm][i] and sc[arm][i] is not None for arm in (NEW, CTL))]
    dropped = 32 - len(idx)
    print("runs completed: completed runs %s %d, %s %d (need >= 31 each) -> %s | pairs %d, tasks without a pair %d" % (
        NEW, out["counts"][NEW]["completed"], CTL, out["counts"][CTL]["completed"], "HOLDS" if runs_completed else "DOES NOT HOLD", len(idx), dropped))
    out["runs_completed"] = {"holds": runs_completed, "pairs": len(idx), "dropped": dropped}
    if dropped > 2 or len(idx) < 2:
        print("INCOMPLETE: more than 2 tasks have no pair; the three other predictions are not read")
        out["read"] = False
        return finish(a, out, 0)
    A = np.array([sc[NEW][i] for i in idx])
    B = np.array([sc[CTL][i] for i in idx])
    cc = np.array([CC[key_of(tasks[i])] for i in idx])
    out["read"] = True
    out["arms"], out["paired"] = {}, {}
    print("== means over the %d paired tasks: mean [95%% bootstrap interval]" % len(idx))
    for name, M in ((NEW, A), (CTL, B)):
        out["arms"][name] = {}
        line = []
        for j, (k, _) in enumerate(KEYS):
            m, lo, hi = boot(M[:, j])
            out["arms"][name][k] = {"mean": m, "lo": lo, "hi": hi}
            line.append("%s %.2f [%.2f, %.2f]" % (k, m, lo, hi))
        out["arms"][name]["runs_with_penalty"] = int((M[:, 4] > 1e-9).sum())
        print("   %-7s %s | runs with a penalty %d" % (name, " | ".join(line), out["arms"][name]["runs_with_penalty"]))
    print("== %s - %s, paired by task: mean [95%% bootstrap interval] (SE over tasks; tasks up / down)" % (NEW, CTL))
    for j, (k, _) in enumerate(KEYS):
        d = A[:, j] - B[:, j]
        m, lo, hi = boot(d)
        out["paired"][k] = {"mean": m, "lo": lo, "hi": hi, "se": se(d), "up": int((d > 1e-9).sum()), "down": int((d < -1e-9).sum())}
        print("   %-8s %+.4f [%+.4f, %+.4f] (SE %.4f; %d up, %d down)" % (k, m, lo, hi, se(d), out["paired"][k]["up"], out["paired"][k]["down"]))
    p = out["paired"]["score"]
    run_score_gain = p["mean"] >= 2.5 - 1e-9 and p["lo"] > 0
    if run_score_gain:
        reading = "holds"
    elif p["mean"] >= 2.5 - 1e-9:
        reading = "the mean reaches +2.5 but the interval includes 0"
    elif p["mean"] > 0:
        reading = "smaller in real runs (mean between 0 and +2.5)"
    else:
        reading = "the gain of the copies did not carry over to real runs (mean <= 0)"
    print("run-score gain: run score %+.4f (need >= +2.5), 95%% lower bound %+.4f (need > 0) -> %s | reading: %s" % (
        p["mean"], p["lo"], "HOLDS" if run_score_gain else "DOES NOT HOLD", reading))
    h = out["paired"]["hidden"]
    hidden_target_change = abs(h["mean"]) <= 1.5 + 1e-9
    print("hidden-target change: hidden target %+.4f (need within +-1.5) -> %s" % (h["mean"], "HOLDS" if hidden_target_change else "DOES NOT HOLD"))
    m, lo, hi = boot(A[:, 0] - cc)
    final_minus_paper_best = lo >= 15.0 - 1e-9
    print("final system against the paper's best: %s - paper Claude Code on the same %d tasks (paper mean %.2f): %+.2f [%+.2f, %+.2f], lower bound need >= +15 -> %s" % (
        NEW, len(idx), float(cc.mean()), m, lo, hi, "HOLDS" if final_minus_paper_best else "DOES NOT HOLD"))
    out["run_score_gain"] = {"holds": run_score_gain, "reading": reading}
    out["hidden_target_change"] = {"holds": hidden_target_change}
    out["final_minus_paper_best"] = {"holds": final_minus_paper_best, "mean": m, "lo": lo, "hi": hi, "paper_mean": float(cc.mean())}
    m2, lo2, hi2 = boot(B[:, 0] - cc)
    out["control_minus_paper"] = {"mean": m2, "lo": lo2, "hi": hi2}
    print("described: %s - paper Claude Code %+.2f [%+.2f, %+.2f]" % (CTL, m2, lo2, hi2))
    old = [(load(CTL, tasks[i], "s1"), load(CTL, tasks[i], "s2")) for i in idx]
    if all(x is not None and y is not None for x, y in old):
        o = np.array([(x[0] + y[0]) / 2.0 for x, y in old])
        m3, lo3, hi3 = boot(B[:, 0] - o)
        out["environment"] = {"mean": m3, "lo": lo3, "hi": hi3, "flag": abs(m3) > 4.0, "old_mean": float(o.mean())}
        print("described: %s %s (later runs) minus the two-seed mean of seeds 1 and 2 (earlier runs, %.2f): %+.2f [%+.2f, %+.2f]%s" % (
            CTL, SEED, float(o.mean()), m3, lo3, hi3, " -> DIFFERENCE FROM THE EARLIER RUNS ABOVE 4 (the paired run-score gain is not affected)" if abs(m3) > 4.0 else ""))
    else:
        print("described: the seed 1 and 2 scores of %s are not all there; the comparison with the earlier runs is skipped" % CTL)
    return finish(a, out, 0)


def finish(a, out, rc):
    if a.json_out:
        with open(a.json_out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(out, f, indent=1, sort_keys=True)
            f.write("\n")
    return rc


if __name__ == "__main__":
    sys.exit(main())

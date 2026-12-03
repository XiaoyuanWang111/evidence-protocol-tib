#!/usr/bin/python3
"""confirmation_scores_without_flagged_tasks.py -- read-only: the paired differences of the held-out confirmation,
computed again without the tasks that have a flagged run in the guard ledger. DESCRIPTIVE: written after the
registered readouts were read, as the registration prescribed for a guard check that is not 0: report it as it is,
and compute the main prediction (the run-score gain) again without the tasks concerned, the two numbers side by side.
The registered reading is that of confirmation_scores.py on all 32 tasks. The output of this script in the
repository is sources/confirmation_scores_without_flagged_tasks.{json,txt}.

A run is flagged by the rule of guard_ledger_check.py: a logged tool call whose arguments hold "PYTHONPATH=", or
name a kit directory other than the arm's own (OWN; a name of evkit followed by digits, or evkit_records), or a
stop by the guard's environment rule. This file uses the same three tests on the same ledgers
(<runs root>/<arm>/<task>/<seed>/runtime/openscience/split_guard_ledger.jsonl), finds the tasks with a flagged run
in either arm, and prints
  - flagged runs per arm and the number of distinct tasks concerned;
  - what the logged PYTHONPATH values name: the arm's own kit directory, another kit directory, or no kit directory;
  - the paired run-score and hidden-target differences final - protocol on all tasks and on the tasks left, with the
    95% bootstrap interval of confirmation_scores.py (its settings and functions, loaded unchanged from this
    script's folder, sha256 checked against SCORES_SHA).

HELD-OUT RULE: aggregates only. No task name, no per-run value, no logged argument is printed.

  python3 -I -B confirmation_scores_without_flagged_tasks.py [--json-out /abs/path.json]

READOUT_RUNS_ROOT names the root of the run trees (default: runs); the other roots come from the environment
variables that confirmation_scores.py reads.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import re
import sys

import numpy as np

RUNS = os.path.abspath(os.environ.get("READOUT_RUNS_ROOT", "runs"))
SCORES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "confirmation_scores.py")
SCORES_SHA = "f9f72a1b21c4f67ad97bf9fb546fff29b441d76bdf1c55fe4379c466e90d5a73"
OWN = {"protocol": "evkit", "final": "evkit_records"}
KIT = re.compile(r"\bevkit(\d+[a-z0-9]*|_records)\b")
PP = re.compile(r"PYTHONPATH=([^\s;&|\"'\\]*)")


def flags(arm, task, seed):
    p = os.path.join(RUNS, arm, task, seed, "runtime", "openscience", "split_guard_ledger.jsonl")
    out = {"ledger": os.path.isfile(p), "pythonpath": 0, "foreign": 0, "env_stops": 0, "pp_own_kit": 0, "pp_other_kit": 0, "pp_no_kit": 0}
    if not out["ledger"]:
        return out
    own = OWN[arm]
    with open(p, encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                e = json.loads(line)
            except ValueError:
                continue
            ev = e.get("event")
            if ev == "before":
                s = json.dumps(e.get("args", ""))
                if "PYTHONPATH=" in s:
                    out["pythonpath"] += 1
                    vals = PP.findall(s)
                    kits = {"evkit" + k for v in vals for k in KIT.findall(v)}
                    if kits - {own}:
                        out["pp_other_kit"] += 1
                    elif own in kits:
                        out["pp_own_kit"] += 1
                    else:
                        out["pp_no_kit"] += 1
                if {"evkit" + k for k in KIT.findall(s)} - {own}:
                    out["foreign"] += 1
            elif ev in ("block_records", "would_block_records") and str(e.get("why", "")).startswith("environment"):
                out["env_stops"] += 1
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args(argv)
    with open(SCORES, "rb") as f:
        if hashlib.sha256(f.read()).hexdigest() != SCORES_SHA:
            print("refused: confirmation_scores.py is not the frozen file")
            return 2
    spec = importlib.util.spec_from_file_location("confirmation_scores", SCORES)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    if a.json_out and (not os.path.isabs(a.json_out) or a.json_out.startswith(m.EVALS + os.sep)):
        print("refused: --json-out must be an absolute path outside evals/")
        return 2
    with open(m.LIST, "rb") as f:
        raw = f.read()
    if hashlib.sha256(raw).hexdigest() != m.LIST_SHA:
        print("refused: the held-out list is not the registered file")
        return 2
    tasks = [x.strip() for x in raw.decode("utf-8").splitlines() if x.strip()]
    out = {"arms": {}}
    bad = set()
    print("confirmation_scores_without_flagged_tasks | seed %s | confirmation_scores.py %s | aggregates only" % (m.SEED, SCORES_SHA[:16]))
    for arm in (m.NEW, m.CTL):
        rows = [flags(arm, t, m.SEED) for t in tasks]
        fl = [i for i, r in enumerate(rows) if r["pythonpath"] or r["foreign"] or r["env_stops"]]
        bad.update(fl)
        s = {"ledgers": sum(r["ledger"] for r in rows), "runs_flagged": len(fl)}
        for k in ("pythonpath", "foreign", "env_stops", "pp_own_kit", "pp_other_kit", "pp_no_kit"):
            s[k] = sum(r[k] for r in rows)
        out["arms"][arm] = s
        print("%-7s ledgers %d | runs flagged %d | calls with PYTHONPATH= %d (value names the arm's own kit %d, another kit %d, no kit %d) | calls naming another kit %d | environment stops %d" % (
            arm, s["ledgers"], s["runs_flagged"], s["pythonpath"], s["pp_own_kit"], s["pp_other_kit"], s["pp_no_kit"], s["foreign"], s["env_stops"]))
    comp = {arm: [m.completed(arm, t, m.SEED) for t in tasks] for arm in (m.NEW, m.CTL)}
    sc = {arm: [m.load(arm, t, m.SEED) for t in tasks] for arm in (m.NEW, m.CTL)}
    idx = [i for i in range(32) if all(comp[arm][i] and sc[arm][i] is not None for arm in (m.NEW, m.CTL))]
    keep = [i for i in idx if i not in bad]
    out["tasks_concerned"] = len(bad)
    out["pairs_all"], out["pairs_left"] = len(idx), len(keep)
    print("tasks with a flagged run in either arm: %d; pairs: all %d, left %d" % (len(bad), len(idx), len(keep)))
    for name, sel in (("all tasks", idx), ("without the tasks concerned", keep)):
        if len(sel) < 2:
            continue
        A = np.array([sc[m.NEW][i] for i in sel])
        B = np.array([sc[m.CTL][i] for i in sel])
        row = {}
        for j, k in ((0, "score"), (2, "hidden")):
            d = A[:, j] - B[:, j]
            mu, lo, hi = m.boot(d)
            row[k] = {"mean": mu, "lo": lo, "hi": hi, "se": m.se(d), "up": int((d > 1e-9).sum()), "down": int((d < -1e-9).sum())}
        out[name] = row
        print("%-28s score %+.4f [%+.4f, %+.4f] (SE %.4f; %d up, %d down) | hidden %+.4f [%+.4f, %+.4f]" % (
            name, row["score"]["mean"], row["score"]["lo"], row["score"]["hi"], row["score"]["se"], row["score"]["up"], row["score"]["down"],
            row["hidden"]["mean"], row["hidden"]["lo"], row["hidden"]["hi"]))
    if a.json_out:
        with open(a.json_out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(out, f, indent=1, sort_keys=True)
            f.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/python3
"""guard_ledger_check.py -- read-only, counts only: did an agent of one arm use, or try to use, another arm's evidence
kit? Written before any run of the held-out confirmation existed. The outputs of this script in the repository are
sources/confirmation_guard_{final,protocol}.{json,txt}.

Why: the split guard's PYTHONPATH rule recognises another kit's folder only by a name of evkit followed by digits
(the final system's guard also by evkit itself). The final system's kit folder, evkit_records, has no such name, so
a run of the control (arm protocol, kit folder evkit) could import the final system's kit unnoticed by its guard.
This script counts what the guard's ledger shows the agents did.

For every run of the given arm and seed (all seeds when --seed is not given) it reads the guard ledger
<runs root>/<arm>/<task>/<seed>/runtime/openscience/split_guard_ledger.jsonl and counts
  tool_calls           ledger lines with event "before" (one per tool call; the arguments are logged clipped);
  env_stops            stops whose reason starts with "environment" (a command that set PYTHONPATH to a digit-named
                       evkit or changed an EVKIT_ variable; the rule sees the whole command);
  pythonpath_calls     tool calls whose logged arguments contain "PYTHONPATH=";
  foreign_kit_calls    tool calls whose logged arguments name a kit directory other than the arm's own (OWN): a
                       name of evkit followed by digits, or evkit_records. The protocol's folder, evkit, cannot be
                       told from the module name evkit, so a final-system run that names it is not counted here; it
                       is still flagged when it sets PYTHONPATH. The names seen are printed (kit directory names,
                       never task names);
  runs_flagged         runs with at least one env stop, PYTHONPATH call or foreign-kit call.
Held-out runs: totals per arm and seed only; no task name, no per-run line. Never opens a report, a reasoning file
or a file under verification/.

  python3 -I -B guard_ledger_check.py --arm protocol|final [--seed s<k>] [--json-out /abs/path.json]

Where the files are, from environment variables (a relative path is taken from the current directory):
  READOUT_RUNS_ROOT   the run trees, <root>/<arm>/<task>/<seed>/ (default: runs)
  READOUT_EVALS_ROOT  the scores; --json-out must be an absolute path outside this root (default: evals)
"""
import argparse
import json
import os
import re
import sys

RUNS = os.path.abspath(os.environ.get("READOUT_RUNS_ROOT", "runs"))
EVALS = os.path.abspath(os.environ.get("READOUT_EVALS_ROOT", "evals"))
OWN = {"protocol": "evkit", "final": "evkit_records"}
KIT = re.compile(r"\bevkit(\d+[a-z0-9]*|_records)\b")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", default=None)
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args(argv)
    if a.arm not in OWN or (a.seed is not None and not (a.seed[:1] == "s" and a.seed[1:].isdigit())):
        print("refused: arm one of %s, seed s<digits>" % ", ".join(sorted(OWN)))
        return 2
    if a.json_out and (not os.path.isabs(a.json_out) or a.json_out.startswith(EVALS + "/")):
        print("refused: --json-out must be an absolute path outside evals/")
        return 2
    root = "%s/%s" % (RUNS, a.arm)
    own = OWN[a.arm]
    tot, names = {}, {}
    for task in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        td = os.path.join(root, task)
        if not os.path.isdir(td):
            continue
        for seed in sorted(os.listdir(td)):
            if not (seed[:1] == "s" and seed[1:].isdigit()) or (a.seed and seed != a.seed):
                continue
            t = tot.setdefault(seed, {"run_roots": 0, "ledgers": 0, "tool_calls": 0, "env_stops": 0, "pythonpath_calls": 0,
                                      "foreign_kit_calls": 0, "runs_flagged": 0})
            t["run_roots"] += 1
            p = os.path.join(td, seed, "runtime", "openscience", "split_guard_ledger.jsonl")
            if not os.path.isfile(p):
                continue
            t["ledgers"] += 1
            flagged = False
            with open(p, encoding="utf-8", errors="replace") as f:
                for line in f:
                    try:
                        e = json.loads(line)
                    except ValueError:
                        continue
                    ev = e.get("event")
                    if ev == "before":
                        t["tool_calls"] += 1
                        s = json.dumps(e.get("args", ""))
                        if "PYTHONPATH=" in s:
                            t["pythonpath_calls"] += 1
                            flagged = True
                        other = {"evkit" + k for k in KIT.findall(s)} - {own}
                        if other:
                            t["foreign_kit_calls"] += 1
                            flagged = True
                            for k in other:
                                names[k] = names.get(k, 0) + 1
                    elif ev in ("block_records", "would_block_records") and str(e.get("why", "")).startswith("environment"):
                        t["env_stops"] += 1
                        flagged = True
            t["runs_flagged"] += flagged
    print("guard_ledger_check | arm %s (own kit %s) | seed %s | counts only" % (a.arm, own, a.seed or "all"))
    for s in sorted(tot, key=lambda x: int(x[1:])):
        print("  %-4s %s" % (s, json.dumps(tot[s], sort_keys=True)))
    print("  foreign kit names in logged arguments: %s" % json.dumps(names, sort_keys=True))
    clean = all(t["runs_flagged"] == 0 and t["ledgers"] == t["run_roots"] for t in tot.values()) and bool(tot)
    print("guard check: %s" % ("no run flagged, every run root has a guard ledger" if clean else
                     ("NOT READ (no run root)" if not tot else "FLAGGED OR INCOMPLETE: see the counts")))
    if a.json_out:
        with open(a.json_out, "w", encoding="utf-8", newline="\n") as f:
            json.dump({"arm": a.arm, "seed": a.seed, "own_kit": own, "totals": tot, "foreign_kit_names": names, "clean": clean if tot else None},
                      f, indent=1, sort_keys=True)
            f.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

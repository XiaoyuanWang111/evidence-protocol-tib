#!/usr/bin/python3
"""validation_result_citations.py -- read-only, totals only: how many records lines of the final system's reports
cite a validation result. A descriptive count, written after the registered readouts of the held-out confirmation
were read. The outputs of this script in the repository are
sources/validation_result_citations_{final,protocol}_{development,heldout}.{json,txt}.

For one arm and one set of runs (--set heldout: the 32 held-out tasks at the seed of the held-out confirmation;
--set development: the first five development tasks at the seed of the arm's development runs) it reads
workspace/output/Result.md of each run and counts the lines that start with "Records (evkit):", and of those the
lines that name validation_result.json and the lines that name evidence/evkit.py. It also counts, for the lines that
name evkit.py, how many name validation_result.json too (the line of a separated finding).

HELD-OUT RULE: totals only. No task name, no per-run value, no line of a report is printed.

  python3 -I -B validation_result_citations.py --arm final|protocol --set heldout|development [--json-out /abs/path.json]

Where the files are, from environment variables (a relative path is taken from the current directory):
  READOUT_RUNS_ROOT   the run trees, <root>/<arm>/<task>/<seed>/ (default: runs)
  READOUT_EVALS_ROOT  the scores; --json-out must be an absolute path outside this root (default: evals)
  READOUT_TASK_LISTS  heldout_tasks.txt, the registered list of held-out tasks (sha256 checked), and dev_tasks.txt,
                      the development tasks (default: tasks)
"""
import argparse
import hashlib
import json
import os
import sys

RUNS = os.path.abspath(os.environ.get("READOUT_RUNS_ROOT", "runs"))
EVALS = os.path.abspath(os.environ.get("READOUT_EVALS_ROOT", "evals"))
TASK_LISTS = os.path.abspath(os.environ.get("READOUT_TASK_LISTS", "tasks"))
LIST = os.path.join(TASK_LISTS, "heldout_tasks.txt")
LIST_SHA = "ebad5beba809e22b7acb88de136ac28b61da4fd75eb0da33567ce40545f91eae"
PREFIX = "Records (evkit):"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=("final", "protocol"))
    ap.add_argument("--set", required=True, choices=("heldout", "development"))
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args(argv)
    if a.json_out and (not os.path.isabs(a.json_out) or a.json_out.startswith(EVALS + "/")):
        print("refused: --json-out must be an absolute path outside evals/")
        return 2
    if a.set == "heldout":
        with open(LIST, "rb") as f:
            raw = f.read()
        if hashlib.sha256(raw).hexdigest() != LIST_SHA:
            print("refused: the held-out list is not the registered file")
            return 2
        tasks = [x.strip() for x in raw.decode("utf-8").splitlines() if x.strip()]
        seed = "s7"
    else:
        with open(os.path.join(TASK_LISTS, "dev_tasks.txt"), encoding="utf-8") as f:
            tasks = [x.strip() for x in f if x.strip()][:5]
        seed = "s0" if a.arm == "final" else "s5"
    tot = {"reports_read": 0, "records_lines": 0, "citing_validation_result": 0, "citing_kit_code": 0, "citing_kit_code_and_validation_result": 0,
           "runs_with_a_records_line": 0, "runs_with_a_line_citing_validation_result": 0}
    for t in tasks:
        p = os.path.join(RUNS, a.arm, t, seed, "workspace", "output", "Result.md")
        try:
            with open(p, encoding="utf-8", errors="replace") as f:
                lines = [x.strip() for x in f]
        except OSError:
            continue
        tot["reports_read"] += 1
        rec = [x for x in lines if x.startswith(PREFIX)]
        val = [x for x in rec if "validation_result.json" in x]
        kit = [x for x in rec if "evidence/evkit.py" in x]
        tot["records_lines"] += len(rec)
        tot["citing_validation_result"] += len(val)
        tot["citing_kit_code"] += len(kit)
        tot["citing_kit_code_and_validation_result"] += sum(1 for x in kit if "validation_result.json" in x)
        tot["runs_with_a_records_line"] += bool(rec)
        tot["runs_with_a_line_citing_validation_result"] += bool(val)
    print("validation_result_citations | arm %s | set %s (%d tasks, %s) | totals only" % (a.arm, a.set, len(tasks), seed))
    print("TOTAL %s" % json.dumps(tot, sort_keys=True))
    if a.json_out:
        with open(a.json_out, "w", encoding="utf-8", newline="\n") as f:
            json.dump({"arm": a.arm, "set": a.set, "seed": seed, "tasks": len(tasks), "totals": tot}, f, indent=1, sort_keys=True)
            f.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

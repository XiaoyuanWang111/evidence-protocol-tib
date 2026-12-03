#!/usr/bin/python3
"""records_check_heldout.py -- read-only: the record side of the held-out confirmation of the final system in real
runs, on the HELD-OUT tasks, for one arm (final, or its control, protocol). The outputs of this script in the
repository are sources/confirmation_records_{final,protocol}.{json,txt}.

HELD-OUT RULE: prints and writes aggregates only (counts). No task name, no per-run line. It uses the per-run reader
of the development readout records_check.py (function one(), loaded unchanged from this script's folder, sha256
checked against RECORDS_CHECK_SHA), with that file's records-line tool, run roots, root ledgers and installed kit.
The reader opens the report, the ledger, the run receipt, the adapter receipt and the JSON records the records core
asks for, and never a reasoning.md or a file under verification/.

  python3 -I -B records_check_heldout.py [--arm final|protocol] [--seed s<k>] [--json-out /abs/path.json]

Where the files are, from environment variables (a relative path is taken from the current directory), besides
those that records_check.py reads:
  READOUT_TASK_LISTS  heldout_tasks.txt, the registered list of held-out tasks (sha256 checked), and dev_tasks.txt,
                      the development tasks (default: tasks)
  READOUT_EVALS_ROOT  the scores; --json-out must be an absolute path outside this root (default: evals)

Registered prediction, with its key in the JSON output and the label of the printed line:
  reports_carry_tool_lines  "reports carry the tool's lines": in every run of the final system that completed, the
      final report is identical to the records-line tool's output (the report already carries exactly the lines the
      tool would write) and the kit copy next to the records equals the installed kit: all runs read. Read only if
      at least 16 runs have an expected line.
On the control arm (protocol) the same counts show whether any report carries a records line; the prediction is not
read there.
Described only: sections, lines expected and present, lines citing the kit's code, runs without any line, report
checks with a records violation, phases continued because of one and their outcomes.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys

EVALS = os.path.abspath(os.environ.get("READOUT_EVALS_ROOT", "evals"))
TASK_LISTS = os.path.abspath(os.environ.get("READOUT_TASK_LISTS", "tasks"))
RECORDS_CHECK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "records_check.py")
RECORDS_CHECK_SHA = "791761ea6f6bb392f044e041bd0bf65c578764778c61232426a3ab99b294b88d"
LIST = os.path.join(TASK_LISTS, "heldout_tasks.txt")
LIST_SHA = "ebad5beba809e22b7acb88de136ac28b61da4fd75eb0da33567ce40545f91eae"


def sha_file(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="final")
    ap.add_argument("--seed", default="s7")
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args(argv)
    if a.arm not in ("final", "protocol") or not (a.seed[:1] == "s" and a.seed[1:].isdigit()):
        print("refused: arm final or protocol, seed s<digits>")
        return 2
    if a.json_out and (not os.path.isabs(a.json_out) or a.json_out.startswith(EVALS + "/")):
        print("refused: --json-out must be an absolute path outside evals/")
        return 2
    if sha_file(RECORDS_CHECK) != RECORDS_CHECK_SHA or sha_file(LIST) != LIST_SHA:
        print("refused: records_check.py or the held-out list is not the registered file")
        return 2
    spec = importlib.util.spec_from_file_location("records_check", RECORDS_CHECK)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    if m.sha_file(m.RL) != m.RL_SHA:
        print("refused: the records-line tool is not the registered file")
        return 2
    sp = importlib.util.spec_from_file_location("records_line", m.RL)
    rl = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(rl)
    with open(LIST, encoding="utf-8") as f:
        tasks = [x.strip() for x in f if x.strip()]
    with open(os.path.join(TASK_LISTS, "dev_tasks.txt"), encoding="utf-8") as f:
        dev = {x.strip() for x in f if x.strip()}
    if len(tasks) != 32 or any(t in dev for t in tasks):
        print("refused: the list is not 32 held-out tasks")
        return 2
    rows = [m.one(rl, a.arm, t, a.seed) for t in tasks]
    exist = [r for r in rows if r["root_exists"]]
    ok = [r for r in exist if r.get("report") is not None and r.get("status") is not None]
    done = [r for r in ok if r["status"] == "completed"]
    outc = {}
    for r in done:
        for k, v in r["check"]["outcomes"].items():
            kk = k.split(":", 1)[1] if ":" in k else k
            outc[kk] = outc.get(kk, 0) + v
    tot = {
        "run_roots": len(exist), "read": len(ok), "completed": len(done),
        "identical": sum(r["report"]["identical"] for r in done), "kit_copy_equal": sum(r["kit_copy"]["equal"] for r in done),
        "sections": sum(r["report"]["sections"] for r in done), "expected": sum(r["report"]["expected"] for r in done),
        "present": sum(r["report"]["present"] for r in done), "expected_citing_kit": sum(r["report"]["expected_citing_kit"] for r in done),
        "runs_with_a_line": sum(r["report"]["expected"] > 0 for r in done),
        "runs_with_written_event": sum((r["events"].get("records_lines_written") or 0) > 0 for r in done),
        "checks": sum(r["check"]["checks"] for r in done), "records_checks": sum(r["check"]["records_checks"] for r in done),
        "runs_with_records_violation": sum(r["check"]["records_checks"] > 0 for r in done),
        "phases_continued": sum(r["check"]["continued"] for r in done),
        "records_first_continued": sum(r["check"]["records_first_continued"] for r in done), "records_first_outcomes": outc,
    }
    print("records_check_heldout | arm %s %s | held-out tasks 32 | aggregates only" % (a.arm, a.seed))
    print("TOTAL %s" % json.dumps(tot, sort_keys=True))
    if a.arm != "final":
        reports_carry_tool_lines = None
        print("reports carry the tool's lines: read on arm final only (this arm writes no records line)")
    elif not done or len(ok) != len(exist):
        reports_carry_tool_lines = None
        print("reports carry the tool's lines: NOT READ (%d run roots, %d readable, %d completed)" % (len(exist), len(ok), len(done)))
    elif tot["runs_with_a_line"] < 16:
        reports_carry_tool_lines = None
        print("reports carry the tool's lines: TOO FEW (%d runs have an expected line; needs 16)" % tot["runs_with_a_line"])
    else:
        reports_carry_tool_lines = tot["identical"] == len(done) and tot["kit_copy_equal"] == len(done)
        print("reports carry the tool's lines: report identical to the tool's output in %d of %d completed runs, kit copy equal in %d of %d -> %s" % (
            tot["identical"], len(done), tot["kit_copy_equal"], len(done), "HOLDS" if reports_carry_tool_lines else "DOES NOT HOLD"))
    if a.json_out:
        with open(a.json_out, "w", encoding="utf-8", newline="\n") as f:
            json.dump({"arm": a.arm, "seed": a.seed, "totals": tot, "reports_carry_tool_lines": reports_carry_tool_lines}, f, indent=1, sort_keys=True)
            f.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

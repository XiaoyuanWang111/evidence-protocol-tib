#!/usr/bin/python3
"""records_check.py -- read-only, DEVELOPMENT TASKS ONLY: the record side of real runs of the final system (arm
`final`), whose kit writes a records line into each finding section: the line cites the code that validated the
finding and, for a separated finding, its validation_result.json. The output of this script in the repository is
sources/final_system_development_records.{json,txt}. records_check_heldout.py reads the held-out runs with the
per-run reader of this file.

  python3 -I -B records_check.py [--arm final] [--seed s<k>] [--expect N] [--json-out /abs/path.json]

For each run root <runs root>/<arm>/<task>/<seed> of the 8 development tasks (dev_tasks.txt) that exists:
  status     run_receipt.json "status"
  report     workspace/output/Result.md against the records-line tool: records_line.apply_records (the tool
             code/tools/records_line.py, loaded unchanged, sha256 checked against RL_SHA) applied to the run's own
             final output. identical = the tool changes nothing, i.e. the report already carries exactly the lines
             the tool would write.
  lines      records lines the tool expects / lines present in the report / expected lines citing
             output/evidence/evkit.py / finding sections / sections with no expected line
  kit copy   workspace/output/evidence/evkit.py exists and equals the installed kit's evkit.py (KIT)
  events     lines of the run's root ledger (<ledgers root>/<arm>/<task>/<seed>.jsonl, else the workspace ledger)
             that name records_lines_written (the kit wrote the lines) and final_asserted
  check      from runtime/openscience/adapter_receipt.json: report checks per phase, checks with a records violation
             (missing / stale), phases continued, phases whose first check had a records violation and continued, the
             outcome of those
Run as a script it never reads: reasoning.md, any file under verification/, model thinking, scores, held-out runs.
The tool reads file NAMES under output/ and the JSON records the records core asks for (validation results, split
manifests).

Where the files are, from environment variables (a relative path is taken from the current directory):
  READOUT_RUNS_ROOT     the run trees, <root>/<arm>/<task>/<seed>/ (default: runs)
  READOUT_LEDGERS_ROOT  the root ledgers kept by the ledger service, <root>/<arm>/<task>/<seed>.jsonl (default: ledgers)
  READOUT_TASK_LISTS    dev_tasks.txt, the 8 development tasks (default: tasks)
  EVKIT_DIR             the installed kit of the final system, whose evkit.py is KIT (default: code/kit/evkit_records)

Registered predictions, with the key under "predictions" in the JSON output and the label of the printed line:
  reports_carry_tool_lines  "reports carry the tool's lines": in every run read the report is identical to the
      tool's output, and the kit copy equals the installed kit; read only if at least 3 runs have an expected line
      that cites evkit.py or a replication file (else "too few")
  runs_completed  "runs completed": every run read has status "completed", and the number of runs read equals
      --expect
Exit 0 read; 4 a run root, report or receipt missing; 2 refused. Standard library only; writes only --json-out.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the folder that holds readouts/, tools/, kit/
RUNS = os.path.abspath(os.environ.get("READOUT_RUNS_ROOT", "runs"))
LEDGERS = os.path.abspath(os.environ.get("READOUT_LEDGERS_ROOT", "ledgers"))
TASK_LISTS = os.path.abspath(os.environ.get("READOUT_TASK_LISTS", "tasks"))
RL = os.path.join(CODE, "tools", "records_line.py")
RL_SHA = "602e4d842265f8c2bc429bcaf46ff64d5022e45b891eb3cf0a053d1593e533f7"
KIT = os.path.join(os.environ.get("EVKIT_DIR", os.path.join(CODE, "kit", "evkit_records")), "evkit.py")
CITE = "output/evidence/evkit.py"


def sha_file(p):
    try:
        with open(p, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except OSError:
        return None


def read_json(p):
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def count_events(path, names):
    out = dict.fromkeys(names, 0)
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                for n in names:
                    if '"%s"' % n in line:
                        out[n] += 1
    except OSError:
        return None
    return out


def one(rl, arm, task, seed):
    root = os.path.join(RUNS, arm, task, seed)
    out = {"task": task, "root_exists": os.path.isdir(root)}
    if not out["root_exists"]:
        return out
    out["status"] = (read_json(os.path.join(root, "run_receipt.json")) or {}).get("status")
    od = os.path.join(root, "workspace", "output")
    rp = os.path.join(od, "Result.md")
    if not os.path.isfile(rp):
        out["report"] = None
        return out
    report, events, files, rj = rl.load_output(od)
    new, entries = rl.apply_records(report, events, files, rj)
    exp = [e for e in entries if e.get("line")]
    present = [ln for ln in report.splitlines() if ln.startswith(rl.RECORDS_PREFIX)]
    out["report"] = {
        "identical": new == report,
        "sections": len(entries),
        "expected": len(exp),
        "present": len(present),
        "expected_citing_kit": sum(1 for e in exp if CITE in e["line"]),
        "present_citing_kit": sum(1 for ln in present if CITE in ln),
        "no_line": len(entries) - len(exp),
        "present_equal_expected": sorted(present) == sorted(e["line"] for e in exp),
    }
    kc = os.path.join(od, "evidence", "evkit.py")
    out["kit_copy"] = {"exists": os.path.isfile(kc), "equal": os.path.isfile(kc) and sha_file(kc) == sha_file(KIT)}
    led = os.path.join(LEDGERS, arm, task, seed + ".jsonl")
    src = "root"
    ev = count_events(led, ("records_lines_written", "final_asserted"))
    if ev is None:
        src = "workspace"
        ev = count_events(os.path.join(od, "evidence", "event_ledger.jsonl"), ("records_lines_written", "final_asserted"))
    out["events"] = dict(ev or {}, source=src if ev is not None else "none")
    ad = read_json(os.path.join(root, "runtime", "openscience", "adapter_receipt.json"))
    chk = {"receipt": ad is not None, "checks": 0, "records_checks": 0, "continued": 0, "records_first_continued": 0, "outcomes": {}}
    for phase, rec in ((ad or {}).get("report_check") or {}).items():
        if not isinstance(rec, dict):
            continue
        checks = rec.get("checks") or []
        chk["checks"] += len(checks)
        chk["records_checks"] += sum(1 for c in checks if any(str(v).startswith("records:") for v in (c.get("violations") or [])))
        if rec.get("continued"):
            chk["continued"] += 1
            if checks and any(str(v).startswith("records:") for v in (checks[0].get("violations") or [])):
                chk["records_first_continued"] += 1
                k = "%s:%s" % (phase, rec.get("outcome"))
                chk["outcomes"][k] = chk["outcomes"].get(k, 0) + 1
    out["check"] = chk
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="final")
    ap.add_argument("--seed", default="s0")
    ap.add_argument("--expect", type=int, default=None)
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args(argv)
    if not a.arm.startswith(("final", "protocol")) or not a.seed[:1] == "s" or not a.seed[1:].isdigit():
        print("refused: arm must be final or protocol and seed s<digits>")
        return 2
    if a.json_out and not os.path.isabs(a.json_out):
        print("refused: --json-out must be absolute")
        return 2
    if sha_file(RL) != RL_SHA:
        print("refused: %s is not the records-line tool (sha256 differs)" % RL)
        return 2
    spec = importlib.util.spec_from_file_location("records_line", RL)
    rl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rl)
    tasks = [x.strip() for x in open(os.path.join(TASK_LISTS, "dev_tasks.txt"), encoding="utf-8") if x.strip()]
    assert len(tasks) == 8, tasks
    rows = [one(rl, a.arm, t, a.seed) for t in tasks]
    read = [r for r in rows if r["root_exists"]]
    print("records_check | arm %s %s | records-line tool %s | installed kit evkit.py %s" % (a.arm, a.seed, RL_SHA[:16], (sha_file(KIT) or "missing")[:16]))
    bad = 0
    for r in read:
        rep = r.get("report")
        if rep is None or r.get("status") is None:
            bad += 1
            print("  %-46s NOT READ (report or run receipt missing; status %s)" % (r["task"][:46], r.get("status")))
            continue
        c, e, k = r["check"], r["events"], r["kit_copy"]
        print("  %-46s %-9s | identical %s | sections %d, lines expected %d present %d, citing the kit %d/%d, no line %d | kit copy %s | "
              "events written %s asserted %s (%s) | checks %d, with a records violation %d, phases continued %d, of them records-first %d %s" % (
                  r["task"][:46], r["status"], rep["identical"], rep["sections"], rep["expected"], rep["present"], rep["expected_citing_kit"],
                  rep["present_citing_kit"], rep["no_line"], "equal" if k["equal"] else ("differs" if k["exists"] else "missing"),
                  e.get("records_lines_written"), e.get("final_asserted"), e.get("source"), c["checks"], c["records_checks"], c["continued"],
                  c["records_first_continued"], c["outcomes"] or ""))
    ok = [r for r in read if r.get("report") is not None and r.get("status") is not None]
    tot = {
        "runs_read": len(ok), "identical": sum(r["report"]["identical"] for r in ok), "kit_copy_equal": sum(r["kit_copy"]["equal"] for r in ok),
        "completed": sum(r["status"] == "completed" for r in ok), "sections": sum(r["report"]["sections"] for r in ok),
        "expected": sum(r["report"]["expected"] for r in ok), "present": sum(r["report"]["present"] for r in ok),
        "expected_citing_kit": sum(r["report"]["expected_citing_kit"] for r in ok), "runs_with_a_line": sum(r["report"]["expected"] > 0 for r in ok),
        "runs_with_written_event": sum((r["events"].get("records_lines_written") or 0) > 0 for r in ok),
        "checks": sum(r["check"]["checks"] for r in ok), "records_checks": sum(r["check"]["records_checks"] for r in ok),
        "runs_with_records_violation": sum(r["check"]["records_checks"] > 0 for r in ok), "phases_continued": sum(r["check"]["continued"] for r in ok),
        "records_first_continued": sum(r["check"]["records_first_continued"] for r in ok),
    }
    print("TOTAL %s" % json.dumps(tot, sort_keys=True))
    preds = {}
    if not ok or bad:
        print("the two predictions: NOT READ (%d run(s) not read, %d read)" % (bad, len(ok)))
        preds = {"read": False}
    else:
        if tot["runs_with_a_line"] < 3:
            reports_carry_tool_lines = None
            print("reports carry the tool's lines: TOO FEW (only %d run(s) have an expected line; needs 3)" % tot["runs_with_a_line"])
        else:
            reports_carry_tool_lines = tot["identical"] == len(ok) and tot["kit_copy_equal"] == len(ok)
            print("reports carry the tool's lines: report identical to the tool's output in %d of %d runs, kit copy equal in %d of %d -> %s" % (
                tot["identical"], len(ok), tot["kit_copy_equal"], len(ok), "HOLDS" if reports_carry_tool_lines else "DOES NOT HOLD"))
        runs_completed = tot["completed"] == len(ok) and (a.expect is None or len(ok) == a.expect)
        print("runs completed: completed %d of %d runs read%s -> %s" % (tot["completed"], len(ok), "" if a.expect is None else " (expected %d)" % a.expect,
                                                           "HOLDS" if runs_completed else "DOES NOT HOLD"))
        preds = {"read": True, "reports_carry_tool_lines": reports_carry_tool_lines, "runs_completed": runs_completed}
    if a.json_out:
        with open(a.json_out, "w", encoding="utf-8", newline="\n") as f:
            json.dump({"arm": a.arm, "seed": a.seed, "rows": rows, "totals": tot, "predictions": preds}, f, indent=1, default=str)
            f.write("\n")
    return 4 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/python3
"""What the review phases and the protocol each cost, on the 32 held-out tasks. Read-only.

The three systems of the round that separated the review phases from the protocol,
seed 0:
    baseline                 the baseline
    baseline_review_phases   the baseline plus a self-review turn, a referee and a revision turn
    earlier_protocol         baseline_review_phases plus an earlier form of the protocol, with its split turn and
                             its guard
The measures and the files they are counted from are those of run_cost.py: model calls, prompt tokens, output
tokens, tool calls and run time, from run_receipt.json, stdout.txt and the referee's record or ledger. No score is
read.

Some of these runs are kept in archives, so the script reads a folder of runs or a tar archive, in two steps:

    phase_cost.py count SYSTEM SEED --tree RUNS_DIR [--tasks LIST] > counts_SYSTEM.json
    phase_cost.py count SYSTEM SEED --tar ARCHIVE   [--tasks LIST] > counts_SYSTEM.json
        One record per run. These files hold per-run values of held-out tasks and stay out of the repository.
        SEED is the folder name of the seed (s0). An archive is read as a stream; nothing is extracted and nothing
        is written.

    phase_cost.py combine counts_baseline.json counts_baseline_review_phases.json counts_earlier_protocol.json
        Held-out aggregates only, printed as JSON: means over tasks, ratios of means and paired differences with a
        95% percentile bootstrap over tasks (10,000 task resamples, numpy default_rng(0)), counts. No task name
        and no per-task value. The task set is that of the first file.

Output: sources/phase_cost.json.
"""

import argparse
import datetime as dt
import json
import os
import statistics
import sys
import tarfile

MEASURES = ("calls_total", "calls_agent", "calls_referee", "prompt_tokens", "output_tokens", "tool_calls", "minutes")
PAIRS = (
    ("baseline_review_phases", "baseline"),
    ("earlier_protocol", "baseline_review_phases"),
    ("earlier_protocol", "baseline"),
)
RESAMPLES = 10000
STREAM = "stdout.txt"
RECEIPT = "run_receipt.json"
RECORD = "workspace/output/verification/referee_record.json"
LEDGER = "runtime/openscience/referee_ledger.jsonl"


def agent_stream(lines):
    """Model calls, tool calls, prompt tokens and output tokens of the agent session, and its number of sessions."""
    calls = tools = prompt = output = 0
    sessions = set()
    for line in lines:
        head = line[:48]
        if "tool_use" in head:
            tools += 1
        elif "step_finish" in head:
            event = json.loads(line)
            tokens = event["part"].get("tokens") or {}
            cache = tokens.get("cache") or {}
            calls += 1
            prompt += (tokens.get("input") or 0) + (cache.get("read") or 0) + (cache.get("write") or 0)
            output += (tokens.get("output") or 0) + (tokens.get("reasoning") or 0)
            sessions.add(event.get("sessionID") or event["part"].get("sessionID"))
    return {"calls": calls, "tools": tools, "prompt": prompt, "output": output, "sessions": len(sessions)}


def referee_record(text):
    usage = json.loads(text).get("usage") or {}
    if "calls" not in usage:
        return None
    return {
        "calls": usage["calls"],
        "prompt": usage.get("prompt_tokens", 0),
        "output": usage.get("completion_tokens", 0),
    }


def referee_ledger(lines):
    calls = prompt = output = 0
    for line in lines:
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get("event") != "llm":
            continue
        usage = event.get("usage") or {}
        calls += 1
        prompt += usage.get("prompt_tokens", 0) or 0
        output += usage.get("completion_tokens", 0) or 0
    return {"calls": calls, "prompt": prompt, "output": output}


def receipt(text):
    data = json.loads(text)
    start = dt.datetime.fromisoformat(data["started_at"])
    end = dt.datetime.fromisoformat(data["finished_at"])
    return {"minutes": (end - start).total_seconds() / 60.0, "status": data.get("status")}


def text_lines(handle):
    """The lines of a binary handle as text; a member of a streamed archive cannot be wrapped as a text file."""
    for raw in handle:
        yield raw.decode("utf-8", errors="replace")


def take(parts, kind, handle):
    """Read one of a run's four files from a binary handle into the run's parts."""
    if kind == STREAM:
        parts["stream"] = agent_stream(text_lines(handle))
    elif kind == RECEIPT:
        parts["receipt"] = receipt(handle.read().decode("utf-8"))
    elif kind == RECORD:
        parts["record"] = referee_record(handle.read().decode("utf-8"))
    elif kind == LEDGER:
        parts["ledger"] = referee_ledger(text_lines(handle))


def measures(parts):
    """One run's measures from its parts, or None when the run has no receipt or no event stream."""
    if "stream" not in parts or "receipt" not in parts:
        return None
    stream, record, ledger = parts["stream"], parts.get("record"), parts.get("ledger")
    referee, source = (record, "record") if record else (ledger, "ledger") if ledger else (None, "none")
    referee = referee or {"calls": 0, "prompt": 0, "output": 0}
    return {
        "calls_total": stream["calls"] + referee["calls"],
        "calls_agent": stream["calls"],
        "calls_referee": referee["calls"],
        "prompt_tokens": stream["prompt"] + referee["prompt"],
        "output_tokens": stream["output"] + referee["output"],
        "tool_calls": stream["tools"],
        "minutes": parts["receipt"]["minutes"],
        "sessions": stream["sessions"],
        "referee_source": source,
        "record_equals_ledger": None if not (record and ledger) else record["calls"] == ledger["calls"],
        "status": parts["receipt"]["status"],
    }


def count(args):
    wanted = None
    if args.tasks:
        with open(args.tasks, encoding="utf-8") as f:
            wanted = {line.strip() for line in f if line.strip()}
    kinds = (STREAM, RECEIPT, RECORD, LEDGER)
    runs = {}
    if args.tree:
        arm_dir = os.path.join(args.tree, args.arm)
        for task in sorted(os.listdir(arm_dir)):
            root = os.path.join(arm_dir, task, args.seed)
            if (wanted is not None and task not in wanted) or not os.path.isdir(root):
                continue
            parts = runs.setdefault(task, {})
            for kind in kinds:
                path = os.path.join(root, *kind.split("/"))
                if os.path.exists(path):
                    with open(path, "rb") as handle:
                        take(parts, kind, handle)
    else:
        with tarfile.open(args.tar, "r|*") as archive:
            for member in archive:
                if not member.isfile():
                    continue
                pieces = member.name.split("/")
                if args.arm not in pieces:
                    continue
                pieces = pieces[pieces.index(args.arm) :]
                if len(pieces) < 4 or pieces[2] != args.seed:
                    continue
                task, kind = pieces[1], "/".join(pieces[3:])
                if kind not in kinds or (wanted is not None and task not in wanted):
                    continue
                take(runs.setdefault(task, {}), kind, archive.extractfile(member))
    out = {"arm": args.arm, "seed": args.seed, "runs": {task: measures(parts) for task, parts in sorted(runs.items())}}
    json.dump(out, sys.stdout, indent=1, sort_keys=True)
    sys.stdout.write("\n")
    return 0


def combine(args):
    import numpy as np  # noqa: PLC0415  (the count step runs where numpy may be missing)

    def interval(samples):
        return [float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))]

    loaded = []
    for path in args.counts:
        with open(path, encoding="utf-8") as f:
            loaded.append(json.load(f))
    tasks = sorted(loaded[0]["runs"])
    per_task = {}
    out = {"tasks": len(tasks), "resamples": RESAMPLES, "systems": {}, "ratios": {}, "differences": {}}
    for data in loaded:
        rows = [data["runs"].get(task) for task in tasks]
        got = [row for row in rows if row is not None]
        sources, statuses = {}, {}
        for row in got:
            sources[row["referee_source"]] = sources.get(row["referee_source"], 0) + 1
            statuses[str(row["status"])] = statuses.get(str(row["status"]), 0) + 1
        both = [row["record_equals_ledger"] for row in got if row["record_equals_ledger"] is not None]
        per_task[data["arm"]] = rows
        out["systems"][data["arm"]] = {
            "seed": data["seed"],
            "runs": len(got),
            "referee_count_from": sources,
            "runs_with_record_and_ledger": len(both),
            "of_which_equal_call_counts": sum(both),
            "run_status": statuses,
            "mean": {m: float(np.mean([row[m] for row in got])) for m in MEASURES},
            "mean_sessions": float(np.mean([row["sessions"] for row in got])),
            "median_minutes_over_runs": float(statistics.median(row["minutes"] for row in got)),
        }
    rng = np.random.default_rng(0)
    for top, bottom in PAIRS:
        if top not in per_task or bottom not in per_task:
            continue
        keep = [i for i in range(len(tasks)) if per_task[top][i] is not None and per_task[bottom][i] is not None]
        a = np.array([[per_task[top][i][m] for m in MEASURES] for i in keep], dtype=float)
        b = np.array([[per_task[bottom][i][m] for m in MEASURES] for i in keep], dtype=float)
        draws = rng.integers(0, len(keep), size=(RESAMPLES, len(keep)))
        ratio, diff = {}, {}
        for i, m in enumerate(MEASURES):
            if b[:, i].mean() > 0:
                ratio[m] = {
                    "ratio_of_means": float(a[:, i].mean() / b[:, i].mean()),
                    "interval": interval(a[:, i][draws].mean(axis=1) / b[:, i][draws].mean(axis=1)),
                }
            d = a[:, i] - b[:, i]
            diff[m] = {"mean": float(d.mean()), "interval": interval(d[draws].mean(axis=1))}
        out["ratios"][top + " / " + bottom] = {"tasks": len(keep), "by_measure": ratio}
        out["differences"][top + " - " + bottom] = {"tasks": len(keep), "by_measure": diff}
    json.dump(out, sys.stdout, indent=1, sort_keys=True)
    sys.stdout.write("\n")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("count")
    one.add_argument("arm")
    one.add_argument("seed")
    source = one.add_mutually_exclusive_group(required=True)
    source.add_argument("--tree")
    source.add_argument("--tar")
    one.add_argument("--tasks")
    one.set_defaults(run=count)
    many = commands.add_parser("combine")
    many.add_argument("counts", nargs="+")
    many.set_defaults(run=combine)
    args = parser.parse_args()
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())

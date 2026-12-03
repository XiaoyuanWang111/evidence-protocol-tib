#!/usr/bin/python3
"""What a run costs, by system, on the 32 held-out tasks. Read-only; held-out aggregates only.

Model calls, prompt tokens, output tokens, tool calls and run time of
    the baseline                 seed 0
    the protocol                 seeds 1 and 2 (the per-task mean of the two seeds)
    the protocol, a third seed   seed 7, the control of the held-out confirmation
    the final system             seed 7
Each number is counted from files the run itself wrote:
    run_receipt.json                                    started_at, finished_at
    stdout.txt                                          the event stream of the agent session: one step_finish event
                                                        per model call, with its token counts; one tool_use event per
                                                        tool call
    workspace/output/verification/referee_record.json   the referee's own count of calls and tokens
    runtime/openscience/referee_ledger.jsonl            used when a run has no referee record
Prompt tokens are input tokens plus tokens read from the cache, so the count does not depend on whether the
endpoint reports cache reads. No score is read.

Means are over tasks. Ratios and paired differences carry a 95% percentile bootstrap over tasks (10,000 task
resamples, numpy default_rng(0)), as in heldout_official_scores.py.

Held-out rule: the script prints aggregates only (means, medians, intervals, counts). No task name and no per-task
or per-run value is printed. Nothing is written.

Where the files are, from environment variables (a relative path is taken from the current directory):
    READOUT_RUNS_ROOT    the run folders: <root>/<system>/<task>/s<seed>/ (default: runs)
    READOUT_TASK_LISTS   the folder that holds heldout_tasks.txt, one task per line (default: tasks)

    python3 run_cost.py > run_cost.json

Output: sources/run_cost.json.
"""

import datetime as dt
import json
import os
import statistics
import sys

import numpy as np

RUNS = os.path.abspath(os.environ.get("READOUT_RUNS_ROOT", "runs"))
HELDOUT = os.path.join(os.path.abspath(os.environ.get("READOUT_TASK_LISTS", "tasks")), "heldout_tasks.txt")
SYSTEMS = (
    ("baseline", "baseline", ("s0",)),
    ("protocol_seeds_1_2", "protocol", ("s1", "s2")),
    ("protocol_seed_7", "protocol", ("s7",)),
    ("final_seed_7", "final", ("s7",)),
)
MEASURES = ("calls_total", "calls_agent", "calls_referee", "prompt_tokens", "output_tokens", "tool_calls", "minutes")
RATIOS = (("protocol_seeds_1_2", "baseline"), ("final_seed_7", "protocol_seed_7"))
RESAMPLES = 10000


def agent_stream(path):
    """Model calls, tool calls, prompt tokens and output tokens of the agent session."""
    calls = tools = prompt = output = 0
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            head = line[:48]
            if "tool_use" in head:
                tools += 1
            elif "step_finish" in head:
                tokens = json.loads(line)["part"].get("tokens") or {}
                cache = tokens.get("cache") or {}
                calls += 1
                prompt += (tokens.get("input") or 0) + (cache.get("read") or 0) + (cache.get("write") or 0)
                output += (tokens.get("output") or 0) + (tokens.get("reasoning") or 0)
    return calls, tools, prompt, output


def referee_usage(root):
    """The referee's calls, prompt tokens and output tokens, and where the count came from."""
    record = os.path.join(root, "workspace", "output", "verification", "referee_record.json")
    ledger = os.path.join(root, "runtime", "openscience", "referee_ledger.jsonl")
    if os.path.exists(record):
        with open(record, encoding="utf-8") as f:
            usage = json.load(f).get("usage") or {}
        return usage.get("calls", 0), usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0), "record"
    if os.path.exists(ledger):
        calls = prompt = output = 0
        with open(ledger, encoding="utf-8", errors="replace") as f:
            for line in f:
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
        return calls, prompt, output, "ledger"
    return 0, 0, 0, "none"


def minutes(root):
    with open(os.path.join(root, "run_receipt.json"), encoding="utf-8") as f:
        receipt = json.load(f)
    start = dt.datetime.fromisoformat(receipt["started_at"])
    end = dt.datetime.fromisoformat(receipt["finished_at"])
    return (end - start).total_seconds() / 60.0, receipt.get("status")


def read_run(root):
    """One run's measures, or None when the run has no receipt or no event stream."""
    if not (os.path.exists(os.path.join(root, "run_receipt.json")) and os.path.exists(os.path.join(root, "stdout.txt"))):
        return None
    calls, tools, prompt, output = agent_stream(os.path.join(root, "stdout.txt"))
    referee_calls, referee_prompt, referee_output, source = referee_usage(root)
    elapsed, status = minutes(root)
    return {
        "calls_total": calls + referee_calls,
        "calls_agent": calls,
        "calls_referee": referee_calls,
        "prompt_tokens": prompt + referee_prompt,
        "output_tokens": output + referee_output,
        "tool_calls": tools,
        "minutes": elapsed,
        "referee_source": source,
        "status": status,
    }


def interval(samples):
    return [float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))]


def main():
    with open(HELDOUT, encoding="utf-8") as f:
        tasks = [line.strip() for line in f if line.strip()]
    per_task, out = {}, {"tasks": len(tasks), "resamples": RESAMPLES, "systems": {}, "ratios": {}, "differences": {}}
    for name, arm, seeds in SYSTEMS:
        runs, sources, statuses, all_minutes, rows = 0, {}, {}, [], []
        for task in tasks:
            got = [read_run(os.path.join(RUNS, arm, task, seed)) for seed in seeds]
            got = [run for run in got if run is not None]
            if len(got) != len(seeds):
                rows.append(None)
                continue
            runs += len(got)
            for run in got:
                sources[run["referee_source"]] = sources.get(run["referee_source"], 0) + 1
                statuses[str(run["status"])] = statuses.get(str(run["status"]), 0) + 1
                all_minutes.append(run["minutes"])
            rows.append([sum(run[m] for run in got) / len(got) for m in MEASURES])
        per_task[name] = rows
        full = np.array([row for row in rows if row is not None], dtype=float)
        out["systems"][name] = {
            "arm": arm,
            "seeds": list(seeds),
            "runs": runs,
            "tasks_with_every_seed": len(full),
            "referee_count_from": sources,
            "run_status": statuses,
            "mean": {m: float(full[:, i].mean()) for i, m in enumerate(MEASURES)},
            "median_minutes_over_runs": float(statistics.median(all_minutes)),
        }
    rng = np.random.default_rng(0)
    for top, bottom in RATIOS:
        keep = [i for i in range(len(tasks)) if per_task[top][i] is not None and per_task[bottom][i] is not None]
        a = np.array([per_task[top][i] for i in keep], dtype=float)
        b = np.array([per_task[bottom][i] for i in keep], dtype=float)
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


if __name__ == "__main__":
    sys.exit(main())

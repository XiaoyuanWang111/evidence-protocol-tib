#!/usr/bin/python3
"""Can more samples of the baseline reach one run with the review phases? Read-only.

The first rounds scored three systems with three seeds each on the 32 held-out tasks, under the development judge:
    baseline        the agent with the task turn alone
    self_review     the baseline plus a self-review turn
    review_phases   the baseline plus a self-review turn, a referee and a revision turn
For each task the script takes the baseline's best of k runs, chosen with hindsight by the judge's own score. This
is an upper bound for any rule that picks one of the k runs. It compares that with one run of self_review or of
review_phases (the mean over the system's seeds).

    best_of_k.py scores ARCHIVE TASKS > scores.json
        ARCHIVE: the tar archive of the judge's score folders
                 (development_judge/SYSTEM/TASK/SEED/final/final_scoring_result.json)
        TASKS:   a text file with one held-out task per line
        One record per run. This file holds per-run scores of held-out tasks and stays out of the repository.

    best_of_k.py readout scores.json > best_of_k.json
        Held-out aggregates only: means over tasks, paired differences with a 95% percentile bootstrap over tasks
        (10,000 task resamples, numpy default_rng(0)), counts. No task name and no per-task value.

Two readings, as registered: "scored" uses the runs that have a score; "missing as 0" counts a run without a score
as 0.

    best_of_k.py cost counts_SYSTEM_SEED.json ... > best_of_k_cost.json
        Model calls and tokens per run of the three systems (aggregates only), from the per-run count files that
        `phase_cost.py count` writes for each system and seed.

Output: sources/best_of_k.json and sources/best_of_k_cost.json.
"""

import argparse
import itertools
import json
import sys
import tarfile

ARMS = ("baseline", "self_review", "review_phases")
SEEDS = ("s0", "s1", "s2")
RESULT = "final/final_scoring_result.json"
RESAMPLES = 10000


def scores(args):
    with open(args.tasks, encoding="utf-8") as f:
        tasks = [line.strip() for line in f if line.strip()]
    wanted = set(tasks)
    runs = {arm: {task: {} for task in tasks} for arm in ARMS}
    with tarfile.open(args.archive, "r|*") as archive:
        for member in archive:
            if not member.isfile() or not member.name.endswith("/" + RESULT):
                continue
            pieces = member.name.split("/")
            arm, task, seed = pieces[-5], pieces[-4], pieces[-3]
            if arm not in ARMS or task not in wanted or seed not in SEEDS:
                continue
            data = json.loads(archive.extractfile(member).read().decode("utf-8"))
            ranking = data.get("agent_ranking") or [{}]
            summary = data.get("summary") or {}
            runs[arm][task][seed] = {
                "status": data.get("status"),
                "score": ranking[0].get("mean_score"),
                "complete": summary.get("complete_task_count"),
                "provisional": summary.get("provisional_run_count"),
            }
    json.dump({"tasks": tasks, "runs": runs}, sys.stdout, indent=1, sort_keys=True)
    sys.stdout.write("\n")
    return 0


def readout(args):
    import numpy as np  # noqa: PLC0415  (the scores step runs where numpy may be missing)

    with open(args.scores, encoding="utf-8") as f:
        data = json.load(f)
    tasks = data["tasks"]
    rng = np.random.default_rng(0)

    def run_score(arm, task, seed):
        run = data["runs"][arm][task].get(seed)
        if run is None or run["status"] != "scored" or run["score"] is None or run["complete"] != 1:
            return None
        return float(run["score"])

    def paired(a, b):
        keep = [i for i in range(len(tasks)) if a[i] is not None and b[i] is not None]
        d = np.array([a[i] - b[i] for i in keep], dtype=float)
        draws = rng.integers(0, len(keep), size=(RESAMPLES, len(keep)))
        means = d[draws].mean(axis=1)
        return {
            "tasks": len(keep),
            "mean": float(d.mean()),
            "interval": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
            "tasks_above_0": int((d > 0).sum()),
        }

    def mean_of(values):
        got = [v for v in values if v is not None]
        return {"tasks": len(got), "mean": float(np.mean(got))}

    out = {"tasks": len(tasks), "resamples": RESAMPLES, "arms": {}, "readings": {}}
    table = {arm: [[run_score(arm, task, seed) for seed in SEEDS] for task in tasks] for arm in ARMS}
    for arm in ARMS:
        flat = [v for row in table[arm] for v in row]
        scored = [v for v in flat if v is not None]
        out["arms"][arm] = {
            "runs": len(flat),
            "runs_scored": len(scored),
            "mean_over_scored_runs": float(np.mean(scored)),
            "tasks_by_scored_seeds": {
                str(n): sum(1 for row in table[arm] if sum(v is not None for v in row) == n) for n in range(4)
            },
        }
    for reading in ("scored", "missing_as_0"):
        rows = {
            arm: [
                [v if v is not None else (0.0 if reading == "missing_as_0" else None) for v in row] for row in table[arm]
            ]
            for arm in ARMS
        }

        def one_run(arm, rows=rows):
            return [
                float(np.mean([v for v in row if v is not None])) if any(v is not None for v in row) else None
                for row in rows[arm]
            ]

        def best_of(k, rows=rows):
            values = []
            for row in rows["baseline"]:
                got = [v for v in row if v is not None]
                if len(got) < k:
                    values.append(None)
                else:
                    values.append(float(np.mean([max(c) for c in itertools.combinations(got, k)])))
            return values

        base = {k: best_of(k) for k in (1, 2, 3)}
        best_available = [
            max(v for v in row if v is not None) if any(v is not None for v in row) else None for row in rows["baseline"]
        ]
        block = {
            "one_run": {arm: mean_of(one_run(arm)) for arm in ARMS},
            "baseline_best_of_k": {str(k): mean_of(base[k]) for k in (1, 2, 3)},
            "baseline_best_of_scored_seeds": mean_of(best_available),
            "differences": {},
        }
        for arm in ("self_review", "review_phases"):
            block["differences"][arm + " - baseline"] = paired(one_run(arm), base[1])
            block["differences"][arm + " - baseline best of 2"] = paired(one_run(arm), base[2])
            block["differences"][arm + " - baseline best of 3"] = paired(one_run(arm), base[3])
            block["differences"][arm + " - baseline best of scored seeds"] = paired(one_run(arm), best_available)
        block["differences"]["baseline best of 3 - baseline"] = paired(base[3], base[1])
        out["readings"][reading] = block
    json.dump(out, sys.stdout, indent=1, sort_keys=True)
    sys.stdout.write("\n")
    return 0


def cost(args):
    """Calls and tokens per run of the three arms, from the per-run count files that phase_cost.py count writes."""
    arms = {}
    for path in args.counts:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        arms.setdefault(data["arm"], []).extend(run for run in data["runs"].values() if run is not None)
    out = {}
    for arm, runs in sorted(arms.items()):
        statuses = {}
        for run in runs:
            statuses[str(run["status"])] = statuses.get(str(run["status"]), 0) + 1
        completed = [run for run in runs if run["status"] == "completed"]
        out[arm] = {"runs": len(runs), "run_status": statuses}
        for name, group in (("mean_over_all_runs", runs), ("mean_over_completed_runs", completed)):
            out[arm][name] = {
                m: sum(run[m] for run in group) / len(group)
                for m in ("calls_total", "calls_agent", "calls_referee", "prompt_tokens", "output_tokens")
            }
    json.dump({"arms": out}, sys.stdout, indent=1, sort_keys=True)
    sys.stdout.write("\n")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    three = commands.add_parser("cost")
    three.add_argument("counts", nargs="+")
    three.set_defaults(run=cost)
    one = commands.add_parser("scores")
    one.add_argument("archive")
    one.add_argument("tasks")
    one.set_defaults(run=scores)
    two = commands.add_parser("readout")
    two.add_argument("scores")
    two.set_defaults(run=readout)
    args = parser.parse_args()
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())

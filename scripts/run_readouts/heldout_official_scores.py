#!/usr/bin/python3
"""Means and intervals over the 32 held-out tasks under the official judge. Read-only; held-out aggregates only.

For each component of the official judge's score (run score, quality, hidden target, yield, penalty) the script
gives the mean over the 32 held-out tasks of
    the baseline          seed 0
    the protocol          seeds 1 and 2, and the per-task mean of the two seeds
    records-line copies   copies of the protocol's runs of seeds 1 and 2 with the records line added, and the
                          per-task mean of the two seeds
with a 95% percentile bootstrap over tasks: 10,000 task resamples, numpy default_rng(0), 2.5 and 97.5 percentiles;
two seeds are averaged per task first. It also gives paired differences by task with the same bootstrap and the
standard error over tasks. The run-level difference between the copies and their originals is recomputed as a check
on the readout of the copies (sources/records_line_heldout_copies_official.*).

Held-out rule: the script prints and writes aggregates only (means, intervals, standard errors, counts). No task
name and no per-task or per-run value is printed or written. It reads numeric fields of final_scoring_result.json.

Where the files are, from environment variables (a relative path is taken from the current directory):
    READOUT_EVALS_ROOT    the judges' score folders: <root>/<judge>/<system>/<task>/s<seed>/final/ with
                          final_scoring_result.json, and a marker file s<seed>.done beside each scored run
                          (default: evals). The runs are under official/, the copies under official_heldout_copies/.
    READOUT_TASK_LISTS    the folder that holds dev_tasks.txt, one task per line (default: tasks)
    HELDOUT_COPIES_LIST   the list of the 64 runs that were copied, one run folder per line, each ending in
                          <system>/<task>/s<seed> (default: heldout_copies.txt in READOUT_TASK_LISTS)

    python3 heldout_official_scores.py /abs/out.json

Output: sources/heldout_official_scores.json.
"""

import json
import math
import os
import sys

import numpy as np

T = os.path.abspath(os.environ.get("READOUT_EVALS_ROOT", "evals"))
TASK_LISTS = os.path.abspath(os.environ.get("READOUT_TASK_LISTS", "tasks"))
ORIG = os.path.join(T, "official")
COPY = os.path.join(T, "official_heldout_copies")
LIST = os.path.abspath(os.environ.get("HELDOUT_COPIES_LIST", os.path.join(TASK_LISTS, "heldout_copies.txt")))
KEYS = (
    ("score", "run_score_0_100"),
    ("quality", "top_discovery_quality_0_80"),
    ("hidden", "hidden_target_recovery_0_10"),
    ("yield", "yield_bonus_0_10"),
    ("penalty", "deterministic_false_claim_penalty_0_10"),
)


def load(root, arm, task, seed):
    base = os.path.join(root, arm, task, seed)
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
    return float(d.std(ddof=1) / math.sqrt(len(d)))


def main(argv):
    if len(argv) != 1 or not os.path.isabs(argv[0]) or argv[0].startswith(T + os.sep):
        print("usage: heldout_official_scores.py /abs/out.json (outside the score folders)")
        return 2
    with open(os.path.join(TASK_LISTS, "dev_tasks.txt"), encoding="utf-8") as f:
        dev = {x.strip() for x in f if x.strip()}
    with open(LIST, encoding="utf-8") as f:
        roots = [x.strip().rstrip("/") for x in f if x.strip() and not x.startswith("#")]
    tasks = sorted({r.split("/")[-2] for r in roots})
    seeds = sorted({r.split("/")[-1] for r in roots})
    arms = sorted({r.split("/")[-3] for r in roots})
    if (
        len(roots) != 64
        or len(tasks) != 32
        or seeds != ["s1", "s2"]
        or arms != ["protocol"]
        or any(t in dev for t in tasks)
    ):
        print("REFUSED: the list is not 64 held-out protocol s1/s2 runs on 32 tasks")
        return 2
    cols = {
        "baseline_seed_0": (ORIG, "baseline", "s0"),
        "protocol_seed_1": (ORIG, "protocol", "s1"),
        "protocol_seed_2": (ORIG, "protocol", "s2"),
        "records_line_seed_1": (COPY, "protocol", "s1"),
        "records_line_seed_2": (COPY, "protocol", "s2"),
    }
    data, missing = {}, {}
    for name, (root, arm, seed) in cols.items():
        rows = [load(root, arm, t, seed) for t in tasks]
        missing[name] = sum(r is None for r in rows)
        data[name] = rows
    print(f"held-out tasks 32 | missing scores per column: {json.dumps(missing, sort_keys=True)}")
    if any(missing.values()):
        print("NOT READ: missing scores")
        return 3
    A = {k: np.array(v) for k, v in data.items()}  # 32 tasks by 5 components
    A["protocol_two_seeds"] = (A["protocol_seed_1"] + A["protocol_seed_2"]) / 2
    A["records_line_two_seeds"] = (A["records_line_seed_1"] + A["records_line_seed_2"]) / 2
    out = {
        "n_tasks": 32,
        "method": (
            "mean over tasks; 95% percentile bootstrap over tasks, 10,000 resamples, numpy default_rng(0); "
            "two seeds averaged per task first; SE = SD over tasks / sqrt(32)"
        ),
        "systems": {},
        "paired": {},
        "check": {},
    }
    print("== system means over the 32 held-out tasks: mean [95% bootstrap interval]")
    for name in (
        "baseline_seed_0",
        "protocol_seed_1",
        "protocol_seed_2",
        "protocol_two_seeds",
        "records_line_seed_1",
        "records_line_seed_2",
        "records_line_two_seeds",
    ):
        out["systems"][name] = {}
        line = []
        for j, (k, _) in enumerate(KEYS):
            m, lo, hi = boot(A[name][:, j])
            out["systems"][name][k] = {"mean": m, "lo": lo, "hi": hi, "se": se(A[name][:, j])}
            line.append(f"{k} {m:.2f} [{lo:.2f}, {hi:.2f}]")
        print(f"   {name:<14s} {' | '.join(line)}")
    print("== paired by task: mean [95% bootstrap interval] (SE over tasks)")
    for name, a, b in (
        ("protocol_two_seeds_minus_baseline", "protocol_two_seeds", "baseline_seed_0"),
        ("protocol_seed_1_minus_baseline", "protocol_seed_1", "baseline_seed_0"),
        ("protocol_seed_2_minus_baseline", "protocol_seed_2", "baseline_seed_0"),
        ("records_line_two_seeds_minus_protocol_two_seeds", "records_line_two_seeds", "protocol_two_seeds"),
        ("records_line_two_seeds_minus_baseline", "records_line_two_seeds", "baseline_seed_0"),
    ):
        out["paired"][name] = {}
        line = []
        for j, (k, _) in enumerate(KEYS):
            d = A[a][:, j] - A[b][:, j]
            m, lo, hi = boot(d)
            out["paired"][name][k] = {
                "mean": m,
                "lo": lo,
                "hi": hi,
                "se": se(d),
                "tasks_up": int((d > 1e-9).sum()),
                "tasks_down": int((d < -1e-9).sum()),
            }
            line.append(f"{k} {m:+.2f} [{lo:+.2f}, {hi:+.2f}] ({se(d):.2f})")
        print(f"   {name:<32s} {' | '.join(line)}")
    runs = np.concatenate(
        [
            A["records_line_seed_1"][:, 0] - A["protocol_seed_1"][:, 0],
            A["records_line_seed_2"][:, 0] - A["protocol_seed_2"][:, 0],
        ]
    )
    out["check"]["official_copies_run_level"] = {"mean": float(runs.mean()), "se": se(runs), "n_runs": 64}
    check = f"run score diff {runs.mean():+.4f} (SE {se(runs):.4f})"
    print(f"== check against the readout of the copies (run level, 64 runs): {check}")
    with open(argv[0], "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, sort_keys=True)
    print("wrote", argv[0])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

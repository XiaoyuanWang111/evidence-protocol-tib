"""offline_item_runs.py -- what the novelty item gives to run scores, and to comparisons of run scores.

A scoring pass without a working search gives rubric item "frozen search for prior art" (6 points of a finding's
score) only to a finding matched to a card (pooled_runs.py, novelty_item.py). A run's quality score is 0.6 times its
best finding score plus 0.2 times its second best, so the item reaches the run score through the two best findings.
This tool reads two sets of runs, A and B, and compares their run scores as given and without the item. It calls no
model and writes aggregates only.

    python3 -I offline_item_runs.py --root ROOT --a protocol:1,protocol:2 --b baseline:0 [--best-of-b] [--json-out FILE]
    python3 -I offline_item_runs.py --selftest

ROOT holds <arm>/<task>/s<seed>/final/final_scoring_result.json, full files or copies that keep only the fields the
readouts read.

  run score without the item   the run score minus (0.6 * first + 0.2 * second best finding score as given) plus the
                               same on finding scores without the item. Where the stored quality is not 0.6 / 0.2
                               of the two best scores (the judge removed a duplicate), the same amount is taken off.
  A, B                         per task, the mean run score over the runs of the set that have a file; with
                               --best-of-b, B is the task's best run of the set, chosen by the score being read
  A - B                        mean over the tasks that have a run of each set, 95% bootstrap interval over tasks
"""

import argparse
import json
import os
import random
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pooled_runs as pool_select  # noqa: E402


def read_run(path):
    with open(path, encoding="utf-8") as f:
        results = json.load(f)["run_results"]
    if len(results) != 1:
        raise SystemExit("a scoring file holds more than one run")
    run, findings = results[0]["run"], results[0]["findings"]
    raw = [float(f.get("score") or 0.0) for f in findings]
    free = [float(f.get("score") or 0.0) - pool_select.novelty_points(f) for f in findings]
    quality = float(run["top_discovery_quality_0_80"])
    given = pool_select.two_best(raw)
    return {
        "score": float(run["run_score_0_100"]),
        "score_free": float(run["run_score_0_100"]) - (given - pool_select.two_best(free)),
        "hidden": float(run["hidden_target_recovery_0_10"]),
        "quality_is_two_best": abs(given - quality) < 0.051,
    }


def read_set(root, wanted):
    by_task = {}
    for arm, seed in wanted:
        arm_dir = os.path.join(root, arm)
        if not os.path.isdir(arm_dir):
            raise SystemExit(f"no directory for arm {arm} under the root")
        for task in sorted(os.listdir(arm_dir)):
            path = os.path.join(arm_dir, task, f"s{seed}", "final", "final_scoring_result.json")
            if os.path.isfile(path):
                by_task.setdefault(task, []).append(read_run(path))
    return by_task


def compare(a, b, best_of_b):
    tasks = sorted(set(a) & set(b))
    rng = random.Random(pool_select.BOOT_SEED)
    out = {"tasks": len(tasks), "runs_a": sum(len(a[t]) for t in tasks), "runs_b": sum(len(b[t]) for t in tasks)}
    runs = [r for t in tasks for r in a[t] + b[t]]
    out["runs_whose_quality_is_the_two_best_findings"] = sum(r["quality_is_two_best"] for r in runs) / len(runs)
    for key, name in (("score", "as_given"), ("score_free", "without_the_item"), ("hidden", "hidden_target")):
        va = [sum(r[key] for r in a[t]) / len(a[t]) for t in tasks]
        if best_of_b and key != "hidden":
            vb = [max(r[key] for r in b[t]) for t in tasks]
        elif best_of_b:  # the hidden target of the run that is best by the score as given
            vb = [max(b[t], key=lambda r: r["score"])["hidden"] for t in tasks]
        else:
            vb = [sum(r[key] for r in b[t]) / len(b[t]) for t in tasks]
        diff = [x - y for x, y in zip(va, vb)]
        low, high = pool_select.interval(diff, rng)
        out[name] = {"a": sum(va) / len(va), "b": sum(vb) / len(vb), "a_minus_b": sum(diff) / len(diff), "interval": [low, high]}
    return out


def render(s, args):
    b = "best of B" if args.best_of_b else "B"
    lines = [f"offline_item_runs | {s['tasks']} tasks | A = {args.a} ({s['runs_a']} runs) | B = {args.b} ({s['runs_b']} runs)"
             f" | quality is the two best findings in {s['runs_whose_quality_is_the_two_best_findings']:.3f} of the runs"]
    for name, label in (("as_given", "run score as given"), ("without_the_item", "run score without the item"), ("hidden_target", "hidden target")):
        v = s[name]
        lines.append(f"  {label:<28s} A {v['a']:6.2f} | {b} {v['b']:6.2f} | A - {b} {v['a_minus_b']:+.2f} [{v['interval'][0]:+.2f}, {v['interval'][1]:+.2f}]")
    return "\n".join(lines)


def selftest():
    def scoring(run_score, quality, findings):
        return {"run_results": [{"run": {"run_score_0_100": run_score, "top_discovery_quality_0_80": quality, "hidden_target_recovery_0_10": 5.0},
                                 "findings": [{"score": s, "novelty_points": n} for s, n in findings]}]}

    with tempfile.TemporaryDirectory() as root:
        for arm, seed, body in (("a", 1, scoring(70.0, 60.0, [(80.0, 6), (60.0, 0)])), ("b", 1, scoring(50.0, 44.0, [(60.0, 0), (40.0, 0)])),
                                ("b", 2, scoring(58.0, 52.0, [(70.0, 6), (50.0, 6)]))):
            folder = os.path.join(root, arm, "T", f"s{seed}", "final")
            os.makedirs(folder)
            with open(os.path.join(folder, "final_scoring_result.json"), "w", encoding="utf-8") as f:
                json.dump(body, f)
        a, b = read_set(root, [("a", 1)]), read_set(root, [("b", 1), ("b", 2)])
        s = compare(a, b, best_of_b=False)
        assert abs(s["as_given"]["a_minus_b"] - (70.0 - 54.0)) < 1e-9
        # a: 70 - 0.6*6 = 66.4; b1: 50; b2: 58 - (0.6*6 + 0.2*6) = 53.2 -> mean 51.6
        assert abs(s["without_the_item"]["a_minus_b"] - (66.4 - 51.6)) < 1e-9
        s = compare(a, b, best_of_b=True)
        assert abs(s["as_given"]["a_minus_b"] - 12.0) < 1e-9 and abs(s["without_the_item"]["a_minus_b"] - (66.4 - 53.2)) < 1e-9
        assert s["runs_whose_quality_is_the_two_best_findings"] == 1.0
    print("selftest ok")
    return 0


def parse_runs(text):
    out = []
    for item in text.split(","):
        arm, seed = item.strip().rsplit(":", 1)
        out.append((arm, int(seed.lstrip("s"))))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root")
    parser.add_argument("--a", help="comma-separated arm:seed")
    parser.add_argument("--b", help="comma-separated arm:seed")
    parser.add_argument("--best-of-b", action="store_true")
    parser.add_argument("--json-out")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    if not (args.root and args.a and args.b):
        parser.error("--root, --a and --b are needed")
    summary = compare(read_set(args.root, parse_runs(args.a)), read_set(args.root, parse_runs(args.b)), args.best_of_b)
    summary.update({"a": args.a, "b": args.b, "best_of_b": args.best_of_b})
    print(render(summary, args))
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(summary, f, indent=1, sort_keys=True)
            f.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

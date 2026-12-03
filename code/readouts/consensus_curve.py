"""consensus_curve.py -- descriptive readings of the consensus selector, from the answers model_selectors.py stored.

Written AFTER the registered readout of model_selectors.py was read. It makes no model call. Everything here is
descriptive. Aggregates only: no task name, no per-task value.

    python3 -I consensus_curve.py --root ROOT --runs protocol:1,protocol:2,earlier_version:1,earlier_version:2 --tasks-dir TASKS \
        --out-dir DIR [--json-out FILE] [--score without-novelty]

Every reading that says "judge score" or "best-judged" reads the score pooled_runs.py hands over: with
--score without-novelty, the score without the points of the novelty item, which a scoring pass without a working
search gives only to a finding matched to a card.

Readings (the groups are the model's grouping of the candidates of all K runs; a card "is in" a group when a run's
matched finding for that card is a member of the group):

  replication   groups by the number of runs that found them: how many there are, and the share that holds a
                matched finding at level 1, at level 0.5 or more
  fewer runs    the consensus selector on every subset of k runs (the grouping restricted to those runs), against
                one run and against the pooled oracle of the same subset
  size          the consensus selector with M = 1 to 6 findings
  controls      M groups drawn at random, each represented by its best-judged member (what grouping and the judge
                score give without the count of runs); the consensus groups represented by a random member (what
                the count of runs gives without the judge score); the consensus groups with every member counted
                (what a finding merged from the group could reach at best); the groups found by one run only, best
                judge score first (the opposite of consensus); and, inside groups that hold matched and unmatched
                members, how often the best-judged member is a matched one
"""

import argparse
import itertools
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_selectors as model_select  # noqa: E402
import pooled_runs as pool_select  # noqa: E402

DRAWS = 200


def groups_of_task(task, runs, answers):
    keys = model_select.candidates(runs)
    row = next((r for r in answers if r["task"] == task and r["call"] == "groups" and r.get("value") is not None), None)
    if row is None:
        return None
    groups = [[(tuple(row["labels"][label][0]), row["labels"][label][1]) for label in group] for group in row["value"]]
    listed = {key for group in groups for key in group}
    groups.extend([key] for key in keys if key not in listed)
    return groups


def consensus(runs, groups, m, rng=None, representative="judge", order="support"):
    def score(key):
        return runs[key[0]]["findings"][key[1]]["score"]

    index = list(range(len(groups)))
    if order == "support":
        index.sort(key=lambda g: (-len({k[0] for k in groups[g]}), -max(score(k) for k in groups[g]), g))
    elif order == "random":
        rng.shuffle(index)
    elif order == "single":  # groups found by one run only, best judge score first
        index = [g for g in index if len({k[0] for k in groups[g]}) == 1]
        index.sort(key=lambda g: (-max(score(k) for k in groups[g]), g))
    chosen = set()
    for g in index[:m]:
        if representative == "all":  # the whole group counts: what a merged finding could reach at best
            chosen.update(groups[g])
        else:
            chosen.add(max(groups[g], key=score) if representative == "judge" else rng.choice(groups[g]))
    return pool_select.hidden_of_findings(runs, chosen)


def restrict(runs, groups, subset):
    sub_runs = {key: runs[key] for key in subset}
    sub_groups = [[k for k in group if k[0] in subset] for group in groups]
    return sub_runs, [g for g in sub_groups if g]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", required=True)
    parser.add_argument("--runs", required=True)
    parser.add_argument("--tasks-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--json-out")
    pool_select.add_score_argument(parser)
    args = parser.parse_args()
    wanted = [(arm, int(seed)) for arm, seed in (item.split(":") for item in args.runs.split(","))]
    pool_select.use_score_argument(args)
    by_task, _ = pool_select.read_runs(args.root, wanted)
    by_task = {t: r for t, r in by_task.items() if os.path.isdir(os.path.join(args.tasks_dir, t))}
    answers = model_select.read_jsonl(os.path.join(args.out_dir, "answers.jsonl"))
    k_all = len(wanted)
    rng = random.Random(20261117)

    replication = {r: {"groups": 0, "full": 0, "half_or_more": 0} for r in range(1, k_all + 1)}
    cards_total = cards_in_multi = 0
    fewer = {k: {"single": [], "consensus": [], "oracle": []} for k in range(1, k_all + 1)}
    size = {m: [] for m in range(1, 7)}
    controls = {"random_groups_best_judged": [], "consensus_random_member": [], "consensus_whole_groups": [],
                "single_run_groups": [], "consensus": [], "single": []}
    within = {"groups": 0, "best_judged_is_matched": 0, "chance": 0.0}
    tasks = 0
    for task in sorted(by_task):
        runs = by_task[task]
        groups = groups_of_task(task, runs, answers)
        if groups is None:
            continue
        tasks += 1
        best_level = {}
        for g, group in enumerate(groups):
            members = set(group)
            for run_key, run in runs.items():
                for level, fid in run["cards"].values():
                    if fid is not None and (run_key, fid) in members:
                        best_level[g] = max(best_level.get(g, 0.0), level)
        for g, group in enumerate(groups):
            r = len({k[0] for k in group})
            replication[r]["groups"] += 1
            replication[r]["full"] += best_level.get(g, 0.0) >= 1.0
            replication[r]["half_or_more"] += best_level.get(g, 0.0) >= 0.5
        group_of = {key: g for g, group in enumerate(groups) for key in group}
        cards = sorted({card for run in runs.values() for card in run["cards"]})
        for card in cards:
            matched = [group_of[(rk, run["cards"][card][1])] for rk, run in runs.items()
                       if card in run["cards"] and run["cards"][card][0] >= 0.5 and run["cards"][card][1] is not None]
            if matched:
                cards_total += 1
                cards_in_multi += any(len({k[0] for k in groups[g]}) > 1 for g in matched)
        for k in range(1, k_all + 1):
            single, cons, oracle = [], [], []
            for subset in itertools.combinations(sorted(runs), k):
                sub_runs, sub_groups = restrict(runs, groups, set(subset))
                single.append(sum(sub_runs[key]["hidden"] for key in subset) / k)
                cons.append(consensus(sub_runs, sub_groups, model_select.M))
                oracle.append(pool_select.pooled_hidden(sub_runs, subset))
            for name, values in (("single", single), ("consensus", cons), ("oracle", oracle)):
                fewer[k][name].append(sum(values) / len(values))
        for m in size:
            size[m].append(consensus(runs, groups, m))
        controls["consensus"].append(consensus(runs, groups, model_select.M))
        controls["single"].append(sum(run["hidden"] for run in runs.values()) / len(runs))
        controls["random_groups_best_judged"].append(
            sum(consensus(runs, groups, model_select.M, rng, order="random") for _ in range(DRAWS)) / DRAWS
        )
        controls["consensus_random_member"].append(
            sum(consensus(runs, groups, model_select.M, rng, representative="random") for _ in range(DRAWS)) / DRAWS
        )
        controls["single_run_groups"].append(consensus(runs, groups, model_select.M, order="single"))
        controls["consensus_whole_groups"].append(consensus(runs, groups, model_select.M, representative="all"))
        matched_keys = {(rk, fid) for rk, run in runs.items() for level, fid in run["cards"].values() if fid is not None and level >= 0.5}
        for group in groups:
            hits = [key in matched_keys for key in group]
            if len(group) > 1 and any(hits) and not all(hits):
                within["groups"] += 1
                best = max(group, key=lambda k: runs[k[0]]["findings"][k[1]]["score"])
                within["best_judged_is_matched"] += best in matched_keys
                within["chance"] += sum(hits) / len(hits)

    boot = random.Random(pool_select.BOOT_SEED)

    def stat(values, base=None):
        diffs = values if base is None else [a - b for a, b in zip(values, base)]
        low, high = pool_select.interval(diffs, boot)
        return {"mean": sum(diffs) / len(diffs), "interval": [low, high]}

    out = {
        "tasks": tasks,
        "runs": [f"{arm}:s{seed}" for arm, seed in wanted],
        "replication": replication,
        "cards_matched_at_half_or_more_in_some_run": cards_total,
        "of_them_in_a_group_found_by_several_runs": cards_in_multi,
        "fewer_runs": {
            str(k): {
                "single": stat(v["single"]),
                "consensus": stat(v["consensus"]),
                "oracle": stat(v["oracle"]),
                "consensus_minus_single": stat(v["consensus"], v["single"]),
            }
            for k, v in fewer.items()
        },
        "size": {str(m): stat(v) for m, v in size.items()},
        "controls": {name: stat(values) for name, values in controls.items()},
        "controls_minus_single": {name: stat(values, controls["single"]) for name, values in controls.items() if name != "single"},
        "consensus_minus_random_groups": stat(controls["consensus"], controls["random_groups_best_judged"]),
        "within_groups_with_matched_and_unmatched_members": within,
    }
    if pool_select.SCORE_MODE != "judge":
        out["judge_score"] = pool_select.SCORE_MODE
        print(f"judge score of a finding: {pool_select.SCORE_MODE}")

    def line(label, s, signed=False):
        f = "{:+.2f}" if signed else "{:.2f}"
        return f"  {label:<44s} " + f.format(s["mean"]) + " [" + f.format(s["interval"][0]) + ", " + f.format(s["interval"][1]) + "]"

    print(f"consensus_curve | {tasks} tasks | runs {', '.join(out['runs'])} | descriptive, written after the registered readout")
    print("groups by the number of runs that found them: groups | share holding a matched finding at level 1 | at 0.5 or more")
    for r, c in replication.items():
        if c["groups"]:
            print(f"  found by {r} run(s): {c['groups']:4d} | {c['full'] / c['groups']:.2f} | {c['half_or_more'] / c['groups']:.2f}")
    print(f"cards matched at 0.5 or more in some run: {cards_total}; of them in a group found by several runs: {cards_in_multi}")
    print("consensus on every subset of k runs: one run | consensus | pooled oracle | consensus minus one run")
    for k, v in out["fewer_runs"].items():
        print(f"  k = {k}: {v['single']['mean']:.2f} | {v['consensus']['mean']:.2f} | {v['oracle']['mean']:.2f} | "
              f"{v['consensus_minus_single']['mean']:+.2f} [{v['consensus_minus_single']['interval'][0]:+.2f}, "
              f"{v['consensus_minus_single']['interval'][1]:+.2f}]")
    print("consensus with M findings: " + ", ".join(f"M = {m}: {v['mean']:.2f}" for m, v in out["size"].items()))
    print("controls, hidden target and difference from one run")
    for name in ("consensus", "consensus_whole_groups", "random_groups_best_judged", "consensus_random_member", "single_run_groups"):
        print(line(name, out["controls"][name]) + " |" + line("", out["controls_minus_single"][name], signed=True).rstrip())
    print(line("consensus minus random groups", out["consensus_minus_random_groups"], signed=True))
    if within["groups"]:
        print(
            f"groups with matched and unmatched members: {within['groups']}; the best-judged member is a matched one in "
            f"{within['best_judged_is_matched'] / within['groups']:.2f} of them (a random member: {within['chance'] / within['groups']:.2f})"
        )
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(out, f, indent=1, sort_keys=True)
            f.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

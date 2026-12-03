"""novelty_item.py -- how far one item of the judge's score follows the card match, in a set of scoring files.

Rubric item "frozen search for prior art" (6 points of a finding's judge score) is scored through a search. A scoring
pass without a working search gets no result for a finding and gives the item 0, except for a finding it matched to
a card, which it scores from the search frozen with that card. In such a pass the item copies the card match, so a
selector that reads the judge score reads the cards. This tool counts it. It calls no model and writes aggregates
only: no task name, no finding text, no per-task value.

    python3 -I novelty_item.py --root ROOT --runs protocol:1,protocol:2,earlier_version:1,earlier_version:2 [--json-out FILE]
    python3 -I novelty_item.py --selftest

ROOT holds <arm>/<task>/s<seed>/final/final_scoring_result.json, full files or copies that keep only the fields the
readouts read (novelty_points and novelty_status per finding). A run that has no file is skipped and counted. A
finding is "matched" when its run's judge named it for a card at level 0.5 or more.

Readings:
  item by match      findings with points on the item, among matched and among unmatched findings; mean points; the
                     status words of the search
  separation         within a task (all runs given), over every pair of one matched and one unmatched finding: how
                     often the matched one has the higher value (ties count half; 0.5 is chance), for the judge
                     score, for the judge score without the item, and for the item alone
"""

import argparse
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pooled_runs as pool_select  # noqa: E402


def read(root, wanted):
    """[(task, matched, score, novelty, status)] over the findings of the runs that have a scoring file."""
    rows, files, missing = [], 0, 0
    for arm, seed in wanted:
        arm_dir = os.path.join(root, arm)
        if not os.path.isdir(arm_dir):
            raise SystemExit(f"no directory for arm {arm} under the root")
        for task in sorted(os.listdir(arm_dir)):
            if not os.path.isdir(os.path.join(arm_dir, task)):
                continue
            path = os.path.join(arm_dir, task, f"s{seed}", "final", "final_scoring_result.json")
            if not os.path.isfile(path):
                missing += 1
                continue
            with open(path, encoding="utf-8") as f:
                results = json.load(f)["run_results"]
            if len(results) != 1:
                raise SystemExit(f"{arm} s{seed}: a scoring file holds {len(results)} runs, expected 1")
            files += 1
            named = {
                m.get("discovery_id") for m in results[0]["run"]["target_matches"] if m.get("discovery_id") and float(m["level"]) >= 0.5
            }
            for finding in results[0]["findings"]:
                status = finding.get("novelty_status")
                if "novelty_points" not in finding:
                    status = ((finding.get("engineering_closure") or {}).get("novelty") or {}).get("status")
                rows.append(
                    (
                        task,
                        finding["discovery_id"] in named,
                        float(finding.get("score") or 0.0),
                        pool_select.novelty_points(finding),
                        status if isinstance(status, str) else "none",
                    )
                )
    return rows, files, missing


def separation(rows, value):
    wins, pairs = 0.0, 0
    by_task = {}
    for row in rows:
        by_task.setdefault(row[0], ([], []))[0 if row[1] else 1].append(value(row))
    for matched, unmatched in by_task.values():
        for a in matched:
            for b in unmatched:
                pairs += 1
                wins += 1.0 if a > b else 0.5 if a == b else 0.0
    return (wins / pairs if pairs else None), pairs


def summarise(rows, files, missing, wanted):
    out = {"runs": [f"{arm}:s{seed}" for arm, seed in wanted], "scoring_files": files, "runs_without_a_file": missing,
           "tasks": len({r[0] for r in rows}), "findings": len(rows), "item_by_match": {}, "separation": {}}
    for name, flag in (("matched", True), ("unmatched", False)):
        part = [r for r in rows if r[1] is flag]
        status = {}
        for r in part:
            status[r[4]] = status.get(r[4], 0) + 1
        out["item_by_match"][name] = {
            "findings": len(part),
            "with_points_on_the_item": sum(r[3] > 0 for r in part),
            "mean_points": sum(r[3] for r in part) / len(part) if part else None,
            "mean_judge_score": sum(r[2] for r in part) / len(part) if part else None,
            "status": dict(sorted(status.items())),
        }
    for name, value in (("judge_score", lambda r: r[2]), ("judge_score_without_the_item", lambda r: r[2] - r[3]), ("item_alone", lambda r: r[3])):
        share, pairs = separation(rows, value)
        out["separation"][name] = {"matched_higher": share, "pairs": pairs}
    return out


def render(s):
    lines = [f"novelty_item | {s['scoring_files']} scoring files | {s['tasks']} tasks | {s['findings']} findings | runs {', '.join(s['runs'])}"
             f" | runs without a file {s['runs_without_a_file']}"]
    for name in ("matched", "unmatched"):
        m = s["item_by_match"][name]
        if not m["findings"]:
            lines.append(f"  {name}: no finding")
            continue
        lines.append(
            f"  {name:<9s} findings {m['findings']:4d} | with points on the item {m['with_points_on_the_item']:4d} "
            f"({m['with_points_on_the_item'] / m['findings']:.2f}) | mean points {m['mean_points']:.2f} | mean judge score {m['mean_judge_score']:.2f}"
        )
        lines.append("            search status: " + ", ".join(f"{k} {v}" for k, v in m["status"].items()))
    lines.append("within a task, a matched finding has the higher value than an unmatched one (0.5 is chance):")
    for name, label in (("judge_score", "judge score"), ("judge_score_without_the_item", "judge score without the item"), ("item_alone", "the item alone")):
        v = s["separation"][name]
        lines.append(f"  {label:<30s} " + (f"{v['matched_higher']:.3f}" if v["matched_higher"] is not None else "n/a") + f" ({v['pairs']} pairs)")
    return "\n".join(lines)


def selftest():
    def scoring(matched_id, findings):
        return {
            "run_results": [
                {
                    "run": {"target_matches": [{"card_id": "A", "level": 1, "discovery_id": matched_id}, {"card_id": "B", "level": 0, "discovery_id": None}]},
                    "findings": [
                        {"discovery_id": fid, "score": score, "actions": [{"action_id": pool_select.NOVELTY_ACTION, "points": pts}],
                         "engineering_closure": {"novelty": {"status": "card" if pts else "failed"}}}
                        for fid, score, pts in findings
                    ],
                }
            ]
        }

    with tempfile.TemporaryDirectory() as root:
        for seed, body in ((1, scoring("f1", [("f1", 70.0, 6), ("f2", 66.0, 0)])), (2, scoring("f2", [("f1", 71.0, 0), ("f2", 69.0, 6)]))):
            folder = os.path.join(root, "arm", "T", f"s{seed}", "final")
            os.makedirs(folder)
            with open(os.path.join(folder, "final_scoring_result.json"), "w", encoding="utf-8") as f:
                json.dump(body, f)
        os.makedirs(os.path.join(root, "arm", "T2"))
        rows, files, missing = read(root, [("arm", 1), ("arm", 2)])
        s = summarise(rows, files, missing, [("arm", 1), ("arm", 2)])
        assert (files, missing, s["findings"]) == (2, 2, 4), (files, missing)
        assert s["item_by_match"]["matched"]["with_points_on_the_item"] == 2 and s["item_by_match"]["unmatched"]["with_points_on_the_item"] == 0
        # matched scores 70, 69; unmatched 66, 71: pairs (70,66) (70,71) (69,66) (69,71) -> 2 of 4
        assert s["separation"]["judge_score"] == {"matched_higher": 0.5, "pairs": 4}
        # without the item: matched 64, 63; unmatched 66, 71 -> 0 of 4
        assert s["separation"]["judge_score_without_the_item"]["matched_higher"] == 0.0
        assert s["separation"]["item_alone"]["matched_higher"] == 1.0
        assert "arm:s1" in render(s)
    print("selftest ok")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root")
    parser.add_argument("--runs", help="comma-separated arm:seed")
    parser.add_argument("--json-out")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    if not (args.root and args.runs):
        parser.error("--root and --runs are needed")
    wanted = []
    for item in args.runs.split(","):
        arm, seed = item.strip().rsplit(":", 1)
        wanted.append((arm, int(seed.lstrip("s"))))
    rows, files, missing = read(args.root, wanted)
    if not rows:
        raise SystemExit("no scoring file found for the runs asked for")
    summary = summarise(rows, files, missing, wanted)
    print(render(summary))
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(summary, f, indent=1, sort_keys=True)
            f.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

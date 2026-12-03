"""pooled_runs.py -- what several runs of one task reach together on the hidden target, and which signal finds it.

Reads the evaluator's final scoring files of finished runs. Starts no run and calls no model.

    <root>/<arm>/<task>/s<seed>/final/final_scoring_result.json

A task has two hidden reference cards. The evaluator gives each card a level (0, 0.5 or 1) and names the finding of
the run that matched it. The hidden target of a run is 10 times the mean level of its two cards.

Readings, all means over tasks, each with a 95% bootstrap interval over tasks:

  single        the hidden target of one run (mean over the runs given)
  pooled, k     the best level of each card over k runs, for every choice of k runs (an oracle: it uses the levels)
  run selectors one run is chosen per task by a signal that does not use the cards:
                  quality   the judge's quality score of the run (0 to 80)
                  central   the run whose findings are closest to the findings of the other runs
                  oracle    the run with the highest hidden target
  finding selectors  M findings are chosen from all findings of the K runs; a card counts at the level of a run
                whose matched finding was chosen:
                  consensus the findings that most other runs also have, skipping near-copies of a chosen finding
                  judge     the findings with the highest judge score, with the same skipping
                  sepval    the findings with the most points in the rubric family "separated validation"
                  position  the findings the runs themselves put first: every run's first finding, then every
                            run's second finding, and so on (within a rank, by support)
                  random    M findings drawn at random (mean of DRAWS draws)
                  oracle    the pooled reading at k = K
                The evaluator names one matched finding per card and run. A second finding of the same run that also
                matches is unknown here, so the finding selectors are lower bounds.

Closeness of two findings is the cosine of their TF-IDF vectors (words and word pairs of the claim text, document
frequencies counted over the findings of the task's K runs). The support of a finding is its mean, over the other
runs, of the closeness to that run's closest finding. A run's centrality is the mean support of its findings.

Two readings ask how much of the pooled gain is the judge's noise instead of a difference between runs:

  closeness     for a card that run A matched: how close A's matched finding is to the closest finding of another
                run B, when B also matched the card and when B missed it. Under pure judge noise the two are equal.
  retest        with --retest-root, a second scoring of the same runs: the best level of each card over the two
                scorings of ONE run, against the mean of the two. This is the pooled gain that noise alone gives
                at k = 2, to be compared with "pooled, k = 2".

The judge score of a finding holds one item that can read the cards: rubric item "frozen search for prior art"
(6 points). A scoring pass without a working search (the development judge's) gets no search result for a finding and
gives the item 0, except for a finding it matched to a card, which it scores from the search frozen with that card.
There the item is a copy of the card match, and a selector that reads the judge score reads the cards.
--score without-novelty takes the points of that item out of every finding's judge score before any selector reads
it, and out of the run's quality score (0.6 of its best finding score plus 0.2 of its second best) what the item adds
to those two. novelty_item.py counts how far the item follows the match in a given set of scoring files, and
offline_item_runs.py reads comparisons of run scores with and without it.

Output: a text readout on stdout and, with --json-out, the same numbers as JSON. No task name and no per-task
value is written, so the tool can read held-out tasks.

    python3 -I pooled_runs.py --root ROOT --runs protocol:1,protocol:2,earlier_version:1,earlier_version:2 [--m 5] [--tau 0.6]
                              [--score without-novelty]
    python3 -I pooled_runs.py --root ROOT --retest-root ROOT2 --runs baseline:0,protocol:7
    python3 -I pooled_runs.py --selftest
"""

import argparse
import itertools
import json
import math
import os
import random
import re
import sys
import tempfile

BOOT_DRAWS = 10000
BOOT_SEED = 20261116
RANDOM_DRAWS = 300
STOPWORDS = frozenset(
    """a an and are as at be been but by for from has have in into is it its of on or that the their there these
    this to was were which with within we our not no than then so such can may also both each per between across
    over under after before all any more most other some only very""".split()
)
TOKEN = re.compile(r"[a-z0-9_]+")
RUN_FILE = re.compile(r"^s(\d+)$")
NOVELTY_ACTION = "independent_origin.frozen_search_prior_art"
SCORE_MODES = ("judge", "without-novelty")
SCORE_MODE = "judge"  # set once by use_score_argument(), before any scoring file is read


def add_score_argument(parser):
    parser.add_argument(
        "--score",
        choices=SCORE_MODES,
        default="judge",
        help="the judge score the selectors read: as the judge gave it, or without the points of the novelty item",
    )


def use_score_argument(args):
    global SCORE_MODE  # noqa: PLW0603
    SCORE_MODE = args.score
    return SCORE_MODE


def novelty_points(finding):
    """Points of the novelty item of one finding, from a full scoring file or from a copy that keeps novelty_points."""
    if "novelty_points" in finding:
        return float(finding["novelty_points"] or 0.0)
    for action in finding.get("actions") or []:
        if action.get("action_id") == NOVELTY_ACTION:
            return float(action.get("points") or 0.0)
    return 0.0


def read_runs(root, wanted, tasks_filter=None):
    """{task: {(arm, seed): run}} for the tasks that have every wanted run."""
    by_task = {}
    for arm, seed in wanted:
        arm_dir = os.path.join(root, arm)
        if not os.path.isdir(arm_dir):
            raise SystemExit(f"no directory for arm {arm} under the root")
        for task in sorted(os.listdir(arm_dir)):
            if tasks_filter is not None and task not in tasks_filter:
                continue
            path = os.path.join(arm_dir, task, f"s{seed}", "final", "final_scoring_result.json")
            if not os.path.isfile(path):
                continue
            with open(path, encoding="utf-8") as f:
                results = json.load(f)["run_results"]
            if len(results) != 1:
                raise SystemExit(f"{arm} s{seed}: a scoring file holds {len(results)} runs, expected 1")
            by_task.setdefault(task, {})[(arm, seed)] = parse_run(results[0])
    complete = {task: runs for task, runs in by_task.items() if len(runs) == len(wanted)}
    return complete, len(by_task) - len(complete)


def parse_run(result):
    run = result["run"]
    cards = {}
    for match in run["target_matches"]:
        cards[match["card_id"]] = (float(match["level"]), match.get("discovery_id"))
    findings = {}
    for finding in result["findings"]:
        families = finding.get("families") or {}
        sepval = (families.get("separated_validation") or {}).get("points", 0)
        score, novelty = float(finding.get("score") or 0.0), novelty_points(finding)
        findings[finding["discovery_id"]] = {
            "text": finding.get("claim_text") or "",
            "score": score - novelty if SCORE_MODE == "without-novelty" else score,
            "sepval": float(sepval or 0.0),
        }
    quality = float(run["top_discovery_quality_0_80"])
    if SCORE_MODE == "without-novelty":
        # quality is 0.6 of the best finding score plus 0.2 of the second best: take off what the item adds there
        given = [float(f.get("score") or 0.0) for f in result["findings"]]
        quality -= two_best(given) - two_best([f["score"] for f in findings.values()])
    return {
        "hidden": float(run["hidden_target_recovery_0_10"]),
        "quality": quality,
        "cards": cards,
        "findings": findings,
    }


def two_best(scores):
    top = sorted(scores, reverse=True)[:2]
    return 0.6 * (top[0] if top else 0.0) + 0.2 * (top[1] if len(top) > 1 else 0.0)


# --- closeness of findings


def terms(text):
    words = [w for w in TOKEN.findall(text.lower()) if len(w) > 1 and w not in STOPWORDS]
    return words + [a + " " + b for a, b in zip(words, words[1:])]


def tfidf_vectors(texts):
    counts = []
    for text in texts:
        count = {}
        for term in terms(text):
            count[term] = count.get(term, 0) + 1
        counts.append(count)
    document_frequency = {}
    for count in counts:
        for term in count:
            document_frequency[term] = document_frequency.get(term, 0) + 1
    n = len(texts)
    vectors = []
    for count in counts:
        vector = {
            term: (1.0 + math.log(tf)) * (math.log((1.0 + n) / (1.0 + document_frequency[term])) + 1.0)
            for term, tf in count.items()
        }
        norm = math.sqrt(sum(value * value for value in vector.values()))
        vectors.append({term: value / norm for term, value in vector.items()} if norm > 0 else {})
    return vectors


def cosine(a, b):
    if len(a) > len(b):
        a, b = b, a
    return sum(value * b.get(term, 0.0) for term, value in a.items())


def task_closeness(runs):
    """Pooled findings of a task: keys (run, finding id), the closeness matrix and each finding's support."""
    keys = [(run_key, fid) for run_key in sorted(runs) for fid in sorted(runs[run_key]["findings"])]
    vectors = tfidf_vectors([runs[run_key]["findings"][fid]["text"] for run_key, fid in keys])
    close = [[cosine(vectors[i], vectors[j]) for j in range(len(keys))] for i in range(len(keys))]
    support = []
    for i, (run_key, _) in enumerate(keys):
        best_in_other_run = {}
        for j, (other_key, _) in enumerate(keys):
            if other_key != run_key:
                best_in_other_run[other_key] = max(best_in_other_run.get(other_key, 0.0), close[i][j])
        support.append(sum(best_in_other_run.values()) / len(best_in_other_run) if best_in_other_run else 0.0)
    return keys, close, support


# --- readings of one task


def pooled_hidden(runs, run_keys):
    cards = sorted({card for key in run_keys for card in runs[key]["cards"]})
    return (
        10.0 * sum(max(runs[key]["cards"].get(card, (0.0, None))[0] for key in run_keys) for card in cards) / len(cards)
    )


def hidden_of_findings(runs, chosen):
    """Hidden target of a set of (run, finding id): a card counts at the level of a run whose matched finding is in it."""
    cards = sorted({card for run in runs.values() for card in run["cards"]})
    total = 0.0
    for card in cards:
        best = 0.0
        for run_key, run in runs.items():
            level, fid = run["cards"].get(card, (0.0, None))
            if fid is not None and (run_key, fid) in chosen:
                best = max(best, level)
        total += best
    return 10.0 * total / len(cards)


def mean_over_ties(runs, signal):
    """Mean hidden target of the runs that share the highest value of a signal."""
    top = max(signal.values())
    tied = [key for key, value in signal.items() if value == top]
    return sum(runs[key]["hidden"] for key in tied) / len(tied)


def choose_findings(order, keys, close, m, tau):
    """The first M findings of an order, skipping a finding closer than TAU to one already chosen; then fill up."""
    chosen, skipped = [], []
    for i in order:
        if len(chosen) == m:
            break
        if any(close[i][j] >= tau for j in chosen):
            skipped.append(i)
        else:
            chosen.append(i)
    for i in skipped:
        if len(chosen) == m:
            break
        chosen.append(i)
    return {keys[i] for i in chosen}


def pearson(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx == 0 or syy == 0:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / math.sqrt(sxx * syy)


def read_task(runs, m, tau, rng):
    run_keys = sorted(runs)
    keys, close, support = task_closeness(runs)
    index_of_run = {key: [i for i, (run_key, _) in enumerate(keys) if run_key == key] for key in run_keys}
    centrality = {key: sum(support[i] for i in index_of_run[key]) / max(1, len(index_of_run[key])) for key in run_keys}
    quality = {key: runs[key]["quality"] for key in run_keys}
    hidden = [runs[key]["hidden"] for key in run_keys]

    out = {"single": sum(hidden) / len(hidden)}
    for k in range(1, len(run_keys) + 1):
        subsets = list(itertools.combinations(run_keys, k))
        out[f"pooled_k{k}"] = sum(pooled_hidden(runs, subset) for subset in subsets) / len(subsets)
    out["run_quality"] = mean_over_ties(runs, quality)
    out["run_central"] = mean_over_ties(runs, centrality)
    out["run_oracle"] = max(hidden)

    def finding_value(i, field):
        run_key, fid = keys[i]
        return runs[run_key]["findings"][fid][field]

    everything = list(range(len(keys)))
    by_support = sorted(everything, key=lambda i: (-support[i], keys[i]))
    by_judge = sorted(everything, key=lambda i: (-finding_value(i, "score"), keys[i]))
    by_sepval = sorted(everything, key=lambda i: (-finding_value(i, "sepval"), -finding_value(i, "score"), keys[i]))
    rank_in_run = {}
    for key in run_keys:
        for rank, i in enumerate(index_of_run[key]):
            rank_in_run[i] = rank
    by_position = sorted(everything, key=lambda i: (rank_in_run[i], -support[i], keys[i]))
    out["find_consensus"] = hidden_of_findings(runs, choose_findings(by_support, keys, close, m, tau))
    out["find_judge"] = hidden_of_findings(runs, choose_findings(by_judge, keys, close, m, tau))
    out["find_sepval"] = hidden_of_findings(runs, choose_findings(by_sepval, keys, close, m, tau))
    out["find_position"] = hidden_of_findings(runs, choose_findings(by_position, keys, close, m, tau))
    draws = []
    for _ in range(RANDOM_DRAWS):
        draws.append(hidden_of_findings(runs, {keys[i] for i in rng.sample(everything, min(m, len(everything)))}))
    out["find_random"] = sum(draws) / len(draws)
    out["find_all"] = hidden_of_findings(runs, set(keys))

    index_of_key = {key: i for i, key in enumerate(keys)}
    hit_pairs, miss_pairs = [], []
    cards = sorted({card for key in run_keys for card in runs[key]["cards"]})
    for card in cards:
        for a in run_keys:
            level_a, fid_a = runs[a]["cards"].get(card, (0.0, None))
            if level_a < 1.0 or (a, fid_a) not in index_of_key:
                continue
            i = index_of_key[(a, fid_a)]
            for b in run_keys:
                if b == a or not index_of_run[b]:
                    continue
                nearest = max(close[i][j] for j in index_of_run[b])
                level_b = runs[b]["cards"].get(card, (0.0, None))[0]
                if level_b >= 1.0:
                    hit_pairs.append(nearest)
                elif level_b == 0.0:
                    miss_pairs.append(nearest)
    out["_close_hit"] = hit_pairs
    out["_close_miss"] = miss_pairs
    out["_corr_quality"] = pearson([quality[key] for key in run_keys], hidden)
    out["_corr_central"] = pearson([centrality[key] for key in run_keys], hidden)
    out["_n_findings"] = len(keys)
    levels = {}
    for key in run_keys:
        for card, (level, _) in runs[key]["cards"].items():
            levels.setdefault(card, []).append(level)
    out["_classes"] = [
        "always full" if min(v) == 1.0 else "never" if max(v) == 0.0 else "mixed" for _, v in sorted(levels.items())
    ]
    out["_mismatch"] = sum(
        1
        for key in run_keys
        if abs(runs[key]["hidden"] - 10.0 * sum(lv for lv, _ in runs[key]["cards"].values()) / len(runs[key]["cards"]))
        > 1e-6
    )
    return out


# --- aggregation over tasks


def interval(values, rng, draws=BOOT_DRAWS):
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(draws))
    return means[int(0.025 * draws)], means[int(0.975 * draws) - 1]


def summarise(per_task, m, tau, wanted):
    rng = random.Random(BOOT_SEED)
    names = [name for name in per_task[0] if not name.startswith("_")]
    n = len(per_task)
    summary = {
        "tasks": n,
        "runs": [f"{arm}:s{seed}" for arm, seed in wanted],
        "m": m,
        "tau": tau,
        "bootstrap_draws": BOOT_DRAWS,
        "readings": {},
        "differences_from_single": {},
    }
    for name in names:
        values = [task[name] for task in per_task]
        low, high = interval(values, rng)
        summary["readings"][name] = {"mean": sum(values) / n, "interval": [low, high]}
        if name != "single":
            diffs = [task[name] - task["single"] for task in per_task]
            low, high = interval(diffs, rng)
            summary["differences_from_single"][name] = {"mean": sum(diffs) / n, "interval": [low, high]}
    single = summary["readings"]["single"]["mean"]
    gap_run = summary["readings"]["run_oracle"]["mean"] - single
    gap_find = summary["readings"]["find_all"]["mean"] - single
    summary["share_of_oracle_gain"] = {
        name: (summary["readings"][name]["mean"] - single) / (gap_run if name.startswith("run_") else gap_find)
        for name in names
        if name.startswith(("run_", "find_")) and (gap_run if name.startswith("run_") else gap_find) > 0
    }
    classes = [c for task in per_task for c in task["_classes"]]
    summary["card_classes"] = {c: classes.count(c) for c in ("always full", "mixed", "never")}
    for signal in ("quality", "central"):
        values = [task[f"_corr_{signal}"] for task in per_task if task[f"_corr_{signal}"] is not None]
        summary[f"within_task_correlation_{signal}_hidden"] = {
            "tasks_with_variance": len(values),
            "mean": sum(values) / len(values) if values else None,
        }
    hit = [x for task in per_task for x in task["_close_hit"]]
    miss = [x for task in per_task for x in task["_close_miss"]]
    summary["closeness_of_a_matched_finding_to_another_run"] = {
        "other_run_matched_the_card": {"pairs": len(hit), "mean": sum(hit) / len(hit) if hit else None},
        "other_run_missed_the_card": {"pairs": len(miss), "mean": sum(miss) / len(miss) if miss else None},
    }
    summary["findings_per_task_pooled"] = sum(task["_n_findings"] for task in per_task) / n
    summary["runs_whose_hidden_is_not_the_card_mean"] = sum(task["_mismatch"] for task in per_task)
    return summary


def signed(x):
    return f"{x:+.2f}"


def render(summary):
    r, d = summary["readings"], summary["differences_from_single"]
    k_max = len(summary["runs"])
    lines = [
        f"pooled_runs: {summary['tasks']} tasks, runs {', '.join(summary['runs'])}; M = {summary['m']}, tau = {summary['tau']}",
        f"cards: {summary['card_classes']} (level over the {k_max} runs)",
        f"single run, hidden target: {r['single']['mean']:.2f} [{r['single']['interval'][0]:.2f}, {r['single']['interval'][1]:.2f}]",
        "",
        "reading                     hidden   difference from single [95%]      share of the oracle gain",
    ]

    def row(name, label):
        share = summary["share_of_oracle_gain"].get(name)
        lines.append(
            f"{label:<27} {r[name]['mean']:6.2f}   {signed(d[name]['mean'])} [{signed(d[name]['interval'][0])}, "
            f"{signed(d[name]['interval'][1])}]" + (f"          {share:5.2f}" if share is not None else "")
        )

    for k in range(2, k_max + 1):
        row(f"pooled_k{k}", f"pooled, k = {k} (oracle)")
    lines.append("")
    row("run_quality", "run by judge quality")
    row("run_central", "run by centrality")
    row("run_oracle", "run by hidden (oracle)")
    lines.append("")
    row("find_consensus", f"{summary['m']} findings by consensus")
    row("find_judge", f"{summary['m']} findings by judge")
    row("find_sepval", f"{summary['m']} findings by sep. val.")
    row("find_position", f"{summary['m']} findings by position")
    row("find_random", f"{summary['m']} findings at random")
    row("find_all", "all findings (oracle)")
    lines.append("")
    for signal in ("quality", "central"):
        c = summary[f"within_task_correlation_{signal}_hidden"]
        if c["mean"] is not None:
            lines.append(
                f"within-task correlation of {signal} and hidden target: {signed(c['mean'])} "
                f"(mean over {c['tasks_with_variance']} tasks where both vary)"
            )
    c = summary["closeness_of_a_matched_finding_to_another_run"]
    if c["other_run_matched_the_card"]["mean"] is not None and c["other_run_missed_the_card"]["mean"] is not None:
        lines.append(
            f"closeness of a matched finding to the closest finding of another run: "
            f"{c['other_run_matched_the_card']['mean']:.3f} when that run matched the card "
            f"({c['other_run_matched_the_card']['pairs']} pairs), "
            f"{c['other_run_missed_the_card']['mean']:.3f} when it missed "
            f"({c['other_run_missed_the_card']['pairs']} pairs)"
        )
    lines.append(f"pooled findings per task: {summary['findings_per_task_pooled']:.1f}")
    if summary["runs_whose_hidden_is_not_the_card_mean"]:
        lines.append(
            f"NOTE: {summary['runs_whose_hidden_is_not_the_card_mean']} runs whose hidden target is not 10 x mean level"
        )
    return "\n".join(lines)


def run(root, wanted, m, tau, tasks_filter=None):
    by_task, incomplete = read_runs(root, wanted, tasks_filter)
    if not by_task:
        raise SystemExit("no task has every run asked for")
    rng = random.Random(BOOT_SEED + 1)
    per_task = [read_task(by_task[task], m, tau, rng) for task in sorted(by_task)]
    summary = summarise(per_task, m, tau, wanted)
    summary["tasks_left_out_for_a_missing_run"] = incomplete
    if SCORE_MODE != "judge":
        summary["judge_score"] = SCORE_MODE
    return summary


def retest(root, retest_root, wanted, tasks_filter=None):
    """Noise-only pooled gain: the best level over two scorings of one run against the mean of the two."""
    first, _ = read_runs(root, wanted, tasks_filter)
    second, _ = read_runs(retest_root, wanted, tasks_filter)
    rng = random.Random(BOOT_SEED + 2)
    gains, single, judgments, changed = [], [], 0, 0
    for task in sorted(set(first) & set(second)):
        task_gain, task_single = [], []
        for key in wanted:
            a, b = first[task][key]["cards"], second[task][key]["cards"]
            cards = sorted(set(a) & set(b))
            best = sum(max(a[c][0], b[c][0]) for c in cards) / len(cards)
            mean = sum((a[c][0] + b[c][0]) / 2 for c in cards) / len(cards)
            task_gain.append(10.0 * (best - mean))
            task_single.append(10.0 * mean)
            judgments += len(cards)
            changed += sum(1 for c in cards if a[c][0] != b[c][0])
        gains.append(sum(task_gain) / len(task_gain))
        single.append(sum(task_single) / len(task_single))
    if not gains:
        raise SystemExit("no task has every run under both roots")
    low, high = interval(gains, rng)
    return {
        "tasks": len(gains),
        "runs": [f"{arm}:s{seed}" for arm, seed in wanted],
        "card_judgments": judgments,
        "judgments_that_changed_level": changed,
        "single_scoring_hidden": sum(single) / len(single),
        "noise_only_pooled_gain_two_scorings": {"mean": sum(gains) / len(gains), "interval": [low, high]},
    }


def render_retest(r):
    g = r["noise_only_pooled_gain_two_scorings"]
    return (
        f"retest: {r['tasks']} tasks, runs {', '.join(r['runs'])}; {r['judgments_that_changed_level']} of "
        f"{r['card_judgments']} card judgments changed level between the two scorings\n"
        f"hidden target of one scoring {r['single_scoring_hidden']:.2f}; best of two scorings of the same run "
        f"{signed(g['mean'])} [{signed(g['interval'][0])}, {signed(g['interval'][1])}] (the pooled gain from noise alone)"
    )


# --- selftest


def selftest():
    def scoring(hidden, quality, cards, findings):
        return {
            "run_results": [
                {
                    "findings": [
                        {
                            "discovery_id": fid,
                            "claim_text": text,
                            "score": score,
                            "families": {"separated_validation": {"points": sepval}},
                        }
                        for fid, text, score, sepval in findings
                    ],
                    "run": {
                        "hidden_target_recovery_0_10": hidden,
                        "top_discovery_quality_0_80": quality,
                        "target_matches": [
                            {"card_id": card, "level": level, "discovery_id": fid} for card, level, fid in cards
                        ],
                    },
                }
            ]
        }

    alpha = "alpha effect rises with dose in the treated cohort"
    beta = "beta decay rate halves under cooling in every batch"
    gamma = "gamma clusters split by site and season in the survey"
    noise = ["zeta one-off outlier in a single plate", "eta spurious drift on the last day", "theta weak trend"]
    # Task T1: run 1 hits card A with f1, run 2 hits card B with f1, run 3 hits nothing. alpha and beta each appear
    # in two runs, so consensus finds them; the judge prefers the noise findings of run 3.
    t1 = {
        ("x", 1): scoring(5.0, 40, [("A", 1, "f1"), ("B", 0, None)], [("f1", alpha, 10, 0), ("f2", noise[0], 20, 5)]),
        ("x", 2): scoring(5.0, 50, [("A", 0, None), ("B", 1, "f1")], [("f1", beta, 10, 0), ("f2", alpha, 5, 0)]),
        ("x", 3): scoring(0.0, 60, [("A", 0, None), ("B", 0, None)], [("f1", beta, 5, 0), ("f2", noise[1], 30, 5)]),
    }
    # Task T2: every run hits card A, none hits card B.
    t2 = {
        ("x", s): scoring(5.0, 40 + s, [("A", 1, "f1"), ("B", 0, None)], [("f1", gamma, 10, 0), ("f2", noise[2], 5, 0)])
        for s in (1, 2, 3)
    }
    with tempfile.TemporaryDirectory() as root:
        for task, runs in (("T1", t1), ("T2", t2)):
            for (arm, seed), content in runs.items():
                folder = os.path.join(root, arm, task, f"s{seed}", "final")
                os.makedirs(folder)
                with open(os.path.join(folder, "final_scoring_result.json"), "w", encoding="utf-8") as f:
                    json.dump(content, f)
        summary = run(root, [("x", 1), ("x", 2), ("x", 3)], m=2, tau=0.6)
    r = summary["readings"]

    def check(name, expected):
        got = r[name]["mean"]
        if abs(got - expected) > 1e-9:
            raise SystemExit(f"selftest FAILED: {name} = {got}, expected {expected}")

    check("single", (10 / 3 + 5.0) / 2)  # T1 runs 5, 5, 0; T2 runs 5, 5, 5
    check("pooled_k3", (10.0 + 5.0) / 2)  # T1 reaches both cards, T2 one
    check("pooled_k2", ((10.0 + 5.0 + 5.0) / 3 + 5.0) / 2)
    check("run_oracle", (5.0 + 5.0) / 2)
    check("run_quality", (0.0 + 5.0) / 2)  # the judge's favourite run of T1 hits nothing
    check("find_consensus", (10.0 + 5.0) / 2)  # alpha (run 1 or 2) and beta (run 2 or 3) ...
    check("find_judge", (0.0 + 5.0) / 2)  # the two noise findings of T1; gamma and a noise finding of T2
    check("find_position", (10.0 + 5.0) / 2)  # the first findings: alpha of run 1, beta of run 2 (run 3's is a copy)
    check("find_all", (10.0 + 5.0) / 2)
    if summary["card_classes"] != {"always full": 1, "mixed": 2, "never": 1}:
        raise SystemExit(f"selftest FAILED: card classes {summary['card_classes']}")
    if summary["runs_whose_hidden_is_not_the_card_mean"] != 0:
        raise SystemExit("selftest FAILED: hidden target and card levels disagree")
    close = summary["closeness_of_a_matched_finding_to_another_run"]
    # T2: gamma against gamma in the other two runs, 6 ordered pairs at closeness 1; T1: no card matched twice.
    if close["other_run_matched_the_card"]["pairs"] != 6 or abs(close["other_run_matched_the_card"]["mean"] - 1) > 1e-9:
        raise SystemExit(f"selftest FAILED: closeness when matched {close['other_run_matched_the_card']}")
    # T1: alpha of run 1 against run 2 (has alpha: 1) and run 3 (none: 0); beta of run 2 against run 1 (0), run 3 (1).
    if close["other_run_missed_the_card"]["pairs"] != 4 or abs(close["other_run_missed_the_card"]["mean"] - 0.5) > 1e-9:
        raise SystemExit(f"selftest FAILED: closeness when missed {close['other_run_missed_the_card']}")
    with tempfile.TemporaryDirectory() as base:
        for label, level_b in (("first", 0), ("second", 1)):
            folder = os.path.join(base, label, "x", "T1", "s1", "final")
            os.makedirs(folder)
            content = scoring(5.0, 40, [("A", 1, "f1"), ("B", level_b, None)], [("f1", alpha, 10, 0)])
            with open(os.path.join(folder, "final_scoring_result.json"), "w", encoding="utf-8") as f:
                json.dump(content, f)
        r = retest(os.path.join(base, "first"), os.path.join(base, "second"), [("x", 1)])
    # card A 1 and 1, card B 0 and 1: best 10, mean 7.5, one of two judgments changed
    if abs(r["noise_only_pooled_gain_two_scorings"]["mean"] - 2.5) > 1e-9 or r["judgments_that_changed_level"] != 1:
        raise SystemExit(f"selftest FAILED: retest {r}")
    print("selftest OK")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", help="label directory that holds <arm>/<task>/s<seed>/final/")
    parser.add_argument("--runs", help="comma-separated arm:seed, for example protocol:1,protocol:2")
    parser.add_argument("--tasks-file", help="read only the tasks named in this file, one per line")
    parser.add_argument("--m", type=int, default=5, help="findings a finding selector may choose (default 5)")
    parser.add_argument("--tau", type=float, default=0.6, help="closeness from which a finding is a near-copy")
    parser.add_argument("--retest-root", help="a second scoring of the same runs: print the noise-only pooled gain")
    parser.add_argument("--json-out", help="write the aggregates here as JSON")
    parser.add_argument("--selftest", action="store_true")
    add_score_argument(parser)
    args = parser.parse_args()
    if args.selftest:
        selftest()
        return 0
    if not args.root or not args.runs:
        parser.error("--root and --runs are required")
    if use_score_argument(args) != "judge":
        print(f"judge score of a finding: {args.score}")
    wanted = []
    for item in args.runs.split(","):
        arm, seed = item.strip().rsplit(":", 1)
        wanted.append((arm, int(seed.lstrip("s"))))
    tasks_filter = None
    if args.tasks_file:
        with open(args.tasks_file, encoding="utf-8") as f:
            tasks_filter = {line.strip() for line in f if line.strip() and not line.startswith("#")}
    if args.retest_root:
        summary = retest(args.root, args.retest_root, wanted, tasks_filter)
        print(render_retest(summary))
    else:
        summary = run(args.root, wanted, args.m, args.tau, tasks_filter)
        print(render(summary))
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(summary, f, indent=1)
            f.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

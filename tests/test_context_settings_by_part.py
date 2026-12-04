"""The change of each part of the score between the two context settings: the readout
sources/context_settings_by_part.json agrees with the two published readouts it was checked against, holds aggregates
only, and the sentences the pages give from it equal it; its script refuses an output inside the score folders.

The script reads score folders that are not in this repository, so its run on them is not part of these tests, as for
the other scripts in scripts/run_readouts/."""

import json
import os
import pathlib
import re
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "run_readouts" / "context_settings_by_part.py"
SYSTEMS = ("baseline", "protocol")
PARTS = ("run_score", "quality", "hidden_target", "yield_less_penalty")
SETTINGS = ("main_readings", "paper_settings")
PAIRED = {"mean", "lower_end", "upper_end", "standard_error", "tasks_up", "tasks_down"}
SUBSETS = ("tasks_whose_run_made_none", "tasks_whose_run_made_some")
SUBSET_PARTS = ("run_score", "quality", "hidden_target")
KINDS = ("package_index", "allowed", "another_refused")
MARGINS = {
    "package_index": "runs_with_a_refused_request_to_the_package_index",
    "allowed": "runs_with_an_allowed_request",
    "another_refused": "runs_with_another_refused_request",
}
TOLERANCE = 1e-9


def source(name):
    return json.loads((ROOT / "sources" / name).read_text(encoding="utf-8"))


def readout():
    return source("context_settings_by_part.json")


def page(*path):
    return ROOT.joinpath(*path).read_text(encoding="utf-8")


def signed(x, digits=2):
    return f"{x:+.{digits}f}".replace("-", "−")


def interval(c):
    return f"{signed(c['mean'])} [{signed(c['lower_end'])}, {signed(c['upper_end'])}]"


def finding(number):
    """The text of one numbered finding on the results page, with the indented paragraphs of its list item."""
    match = re.search(rf"^{number}\. \*\*.*$(?:\n\n    \S.*$)*", page("docs", "results.md"), re.M)
    assert match, number
    return match.group(0)


def paper_finding():
    """The number of the finding at the paper's settings, from its table's caption."""
    caption = r"^\*\*Table \d+\. The protocol and the baseline at the paper's context limits\*\* \(finding (\d+)\)"
    m = re.search(caption, page("docs", "results.md"), re.M)
    assert m
    return int(m.group(1))


def test_means_equal_the_published_readouts():
    out, held, paper = readout(), source("heldout_official_scores.json"), source("scores_at_the_paper_settings.json")
    for system, name in (("baseline", "baseline_seed_0"), ("protocol", "protocol_two_seeds")):
        h, p = held["systems"][name], paper["systems"][system]
        main = {
            "run_score": h["score"]["mean"],
            "quality": h["quality"]["mean"],
            "hidden_target": h["hidden"]["mean"],
            "yield_less_penalty": h["yield"]["mean"] - h["penalty"]["mean"],
        }
        there = {
            "run_score": p["run_score"]["mean"],
            "quality": p["quality"]["mean"],
            "hidden_target": p["hidden_target"]["mean"],
            "yield_less_penalty": p["yield"]["mean"] - p["penalty"]["mean"],
        }
        for part in PARTS:
            ours = out["systems"][system][part]
            assert abs(ours["main_readings"]["mean"] - main[part]) <= TOLERANCE, (system, part)
            assert abs(ours["paper_settings"]["mean"] - there[part]) <= TOLERANCE, (system, part)
            change = ours["paper_settings"]["mean"] - ours["main_readings"]["mean"]
            assert abs(ours["paper_settings_minus_main_readings"]["mean"] - change) <= TOLERANCE, (system, part)
    assert out["tasks"] == paper["tasks"] == held["n_tasks"] == 32 and out["judge"] == paper["judge"] == "official"
    assert out["settings"]["paper_settings"] == paper["settings"]


def test_run_score_changes_equal_the_comparison_with_the_earlier_runs():
    out, earlier = readout(), source("scores_at_the_paper_settings.json")["earlier_runs"]
    for system in SYSTEMS:
        e, ours = earlier[f"{system}_minus_the_earlier_{system}"], out["systems"][system]["run_score"]
        change = ours["paper_settings_minus_main_readings"]
        for key in ("mean", "lower_end", "upper_end"):
            assert abs(change[key] - e[key]) <= TOLERANCE, (system, key)
        assert abs(ours["main_readings"]["mean"] - e["earlier_mean"]) <= TOLERANCE and e["pairs"] == out["tasks"]


def test_hidden_target_protocol_minus_baseline_equals_the_published_readings():
    ours = readout()["protocol_minus_baseline"]["hidden_target"]
    held = source("heldout_official_scores.json")["paired"]["protocol_two_seeds_minus_baseline"]["hidden"]
    paper = source("scores_at_the_paper_settings.json")["protocol_minus_baseline"]["hidden_target"]
    names = {"lower_end": "lo", "upper_end": "hi", "standard_error": "se"}
    for key in PAIRED:
        assert abs(ours["main_readings"][key] - held[names.get(key, key)]) <= TOLERANCE, key
        assert abs(ours["paper_settings"][key] - paper[key]) <= TOLERANCE, key


def test_parts_add_up_to_the_run_score():
    out = readout()
    check = out["check"]
    assert check["parts_sum_to_the_run_score_at_the_paper_settings"] == {
        "runs": 64,
        "runs_within_tolerance": 64,
        "largest_difference": 0.0,
    }
    assert check["against_the_published_readouts"]["values_that_differ"] == 0
    for system in SYSTEMS:
        for setting in (*SETTINGS, "paper_settings_minus_main_readings"):
            mean = {part: out["systems"][system][part][setting]["mean"] for part in PARTS}
            assert abs(mean["run_score"] - mean["quality"] - mean["hidden_target"] - mean["yield_less_penalty"]) < 1e-9
    for part in PARTS:
        changes = [out["systems"][system][part]["paper_settings_minus_main_readings"]["mean"] for system in SYSTEMS]
        assert abs(out["protocol_change_minus_baseline_change"][part]["mean"] - (changes[1] - changes[0])) < 1e-9
    # protocol minus baseline in the hidden target: here minus there equals the protocol's change minus the baseline's
    hidden = out["protocol_minus_baseline"]["hidden_target"]
    moved = hidden["paper_settings"]["mean"] - hidden["main_readings"]["mean"]
    assert abs(moved - out["protocol_change_minus_baseline_change"]["hidden_target"]["mean"]) < 1e-9


def test_readout_holds_aggregates_only():
    out = readout()
    assert set(out) == {
        "about",
        "tasks",
        "judge",
        "settings",
        "method",
        "systems",
        "protocol_change_minus_baseline_change",
        "protocol_minus_baseline",
        "route",
        "check",
    }
    assert "No task, run or per-task value is included: only aggregates." in out["about"]
    assert "not registered" in out["about"]
    assert set(out["systems"]) == set(SYSTEMS)
    for system in SYSTEMS:
        assert set(out["systems"][system]) == set(PARTS)
        for part in PARTS:
            c = out["systems"][system][part]
            assert set(c) == {*SETTINGS, "paper_settings_minus_main_readings"}
            assert set(c["main_readings"]) == set(c["paper_settings"]) == {"mean"}
            assert set(c["paper_settings_minus_main_readings"]) == PAIRED
    assert set(out["protocol_change_minus_baseline_change"]) == set(PARTS)
    assert all(set(c) == PAIRED for c in out["protocol_change_minus_baseline_change"].values())
    assert set(out["protocol_minus_baseline"]) == {"hidden_target"}
    assert set(out["protocol_minus_baseline"]["hidden_target"]) == set(SETTINGS)
    assert all(set(c) == PAIRED for c in out["protocol_minus_baseline"]["hidden_target"].values())
    assert set(out["route"]) == set(SYSTEMS)
    for system in SYSTEMS:
        route = out["route"][system]
        assert set(route) == {
            "runs",
            "runs_with_refused_start_up_requests",
            "start_up_requests_not_refused",
            "runs_whose_own_requests_met_the_route",
            *MARGINS.values(),
            "runs_by_kind",
            "allowed_requests",
            "hosts_answered",
            "hosts_refused",
            *SUBSETS,
        }
        for name in SUBSETS:  # each subset leaves out at least 4 tasks and holds at least 4, so none is withheld
            assert set(route[name]) == {"tasks", *SUBSET_PARTS} and 4 <= route[name]["tasks"] <= out["tasks"] - 4
            assert all(set(route[name][p]) == PAIRED for p in SUBSET_PARTS)
    assert ".org" not in json.dumps(out) and ".dev" not in json.dumps(out)  # no host is named

    def walk(x):  # no list, every count within the tasks, no text but plain words
        if isinstance(x, dict):
            for v in x.values():
                walk(v)
        else:
            assert not isinstance(x, list)
            assert not isinstance(x, str) or not re.search(r"\d{4}|_\d|[A-Z][a-z]+_\d", x), x

    walk({k: v for k, v in out.items() if k != "about"})
    for c in (
        *(out["systems"][s][p]["paper_settings_minus_main_readings"] for s in SYSTEMS for p in PARTS),
        *out["protocol_change_minus_baseline_change"].values(),
        *out["protocol_minus_baseline"]["hidden_target"].values(),
        *(out["route"][s][n][p] for s in SYSTEMS for n in SUBSETS for p in SUBSET_PARTS),
    ):
        assert c["tasks_up"] + c["tasks_down"] <= out["tasks"]
        assert c["lower_end"] <= c["mean"] <= c["upper_end"]


def test_results_page_gives_the_hidden_target_at_the_paper_settings_from_the_readout():
    out, n = readout(), paper_finding()
    hidden = out["protocol_minus_baseline"]["hidden_target"]
    published = source("scores_at_the_paper_settings.json")["protocol_minus_baseline"]["hidden_target"]
    assert interval(hidden["paper_settings"]) == interval(published)
    # what the words say: the sign changes because the baseline's hidden target is lower at the paper's settings (its
    # interval below 0), not because the protocol's is higher (its interval holds 0, its estimate below it)
    assert hidden["main_readings"]["mean"] < 0 < hidden["paper_settings"]["mean"]
    fall = {s: out["systems"][s]["hidden_target"]["paper_settings_minus_main_readings"] for s in SYSTEMS}
    assert fall["baseline"]["upper_end"] < 0
    assert fall["protocol"]["lower_end"] < 0 < fall["protocol"]["upper_end"] and fall["protocol"]["mean"] <= 0
    # finding 5: the move of the hidden target at the paper's settings, after the registered prediction
    assert (
        "so the registered prediction that it contains 0 did not hold. At the paper's own context limits it moves by "
        f"{interval(hidden['paper_settings'])}, because the baseline's hidden target is lower there, not because the "
        f"protocol's is higher (finding {n}). Descriptive except that prediction."
    ) in finding(5)
    assert f"The hidden target moves by {interval(hidden['main_readings'])}, with " in finding(5)
    # the lines of work: the row on truth names this finding and its move of the hidden target
    truth = json.loads(page("data", "fig6_score_and_truth.json"))["truth"]
    sealed = next(r for r in truth if r["measurement"] == "first version")["protocol"][0]
    row = (
        f"| Does the protocol raise truth? | 5, 8, {n} | No: {signed(sealed, 3)}† on sealed truth; the hidden target "
        f"moves by {signed(hidden['main_readings']['mean'])}, and by {signed(hidden['paper_settings']['mean'])} at "
        "the paper's limits |"
    )
    assert f"\n{row}\n" in page("docs", "results.md")


def test_route_counts_agree_with_each_other_and_with_the_published_requests():
    out = readout()
    requests = source("scores_at_the_paper_settings.json")["runs"]
    for system in SYSTEMS:
        route = out["route"][system]
        kinds = {
            "package_index_only": {"package_index"},
            "allowed_only": {"allowed"},
            "another_refused_only": {"another_refused"},
            "package_index_and_allowed": {"package_index", "allowed"},
            "package_index_and_another_refused": {"package_index", "another_refused"},
            "allowed_and_another_refused": {"allowed", "another_refused"},
            "all_three": set(KINDS),
        }
        assert set(route["runs_by_kind"]) == set(kinds)
        assert sum(route["runs_by_kind"].values()) == route["runs_whose_own_requests_met_the_route"]
        for kind, margin in MARGINS.items():
            assert route[margin] == sum(v for k, v in route["runs_by_kind"].items() if kind in kinds[k]), margin
        assert route["runs"] == out["tasks"] == requests[system]["literature_requests"]["runs_with_a_record"]
        none, some = (route[name] for name in SUBSETS)
        assert some["tasks"] == route["runs_whose_own_requests_met_the_route"]
        assert none["tasks"] + some["tasks"] == out["tasks"]
        # the two subsets' changes, weighted by their tasks, give the change over every task
        for part in SUBSET_PARTS:
            whole = out["systems"][system][part]["paper_settings_minus_main_readings"]
            weighted = (none["tasks"] * none[part]["mean"] + some["tasks"] * some[part]["mean"]) / out["tasks"]
            assert abs(weighted - whole["mean"]) < 1e-9, (system, part)
            assert none[part]["tasks_up"] + some[part]["tasks_up"] == whole["tasks_up"], (system, part)
            assert none[part]["tasks_down"] + some[part]["tasks_down"] == whole["tasks_down"], (system, part)
        # the route's own record of the literature requests is the one the paper's settings file gives
        literature = requests[system]["literature_requests"]
        assert route["allowed_requests"] == literature["allowed"]
        assert route["hosts_answered"] == literature["hosts_answered"]
        assert route["hosts_refused"] == literature["hosts_refused"]


def test_results_page_gives_the_route_the_baseline_met_from_the_readout():
    out = readout()
    route = out["route"]["baseline"]
    none = route["tasks_whose_run_made_none"]
    whole = out["systems"]["baseline"]["run_score"]["paper_settings_minus_main_readings"]
    # what the words say: the runs that met the route are those with package installs refused and the one that reached
    # the literature databases, apart; the fall over the other tasks is below 0 and at least the fall over all
    assert route["runs_with_a_refused_request_to_the_package_index"] + route["runs_with_an_allowed_request"] == (
        route["runs_whose_own_requests_met_the_route"]
    )
    kinds = route["runs_by_kind"]
    assert kinds["package_index_and_allowed"] == kinds["all_three"] == 0
    assert none["run_score"]["upper_end"] < 0 and none["run_score"]["mean"] <= whole["mean"]
    for system in SYSTEMS:  # OpenScience's own start-up requests: refused in every run, never let through
        assert out["route"][system]["runs_with_refused_start_up_requests"] == out["route"][system]["runs"] == 32
        assert out["route"][system]["start_up_requests_not_refused"] == 0
    whole_text = signed(whole["mean"])
    assert (
        "which holds the hidden cards. In the runs' own records the baseline's requests met the restricted network in "
        f"{route['runs_whose_own_requests_met_the_route']} of its {route['runs']} runs "
        f"({route['runs_with_a_refused_request_to_the_package_index']} with package installs refused, "
        f"{route['runs_with_an_allowed_request']} that reached the literature databases), and over the other "
        f"{none['tasks']} tasks the baseline here minus the baseline there is {interval(none['run_score'])}, against "
        f"{whole_text} over all {out['tasks']}: the restricted network, as the agent met it, does not account for the "
        "baseline's fall. "
        "OpenScience's own requests at its start, to its model catalogue and a package registry, were refused in every "
        "run of both systems. Nothing kept"
    ) in finding(paper_finding())


def test_sources_page_names_the_readout_and_its_script():
    rows = page("sources", "README.md").split("\n")
    at = next(i for i, x in enumerate(rows) if x.startswith("| `scores_at_the_paper_settings.json` |"))
    row = rows[at + 1]
    assert row.startswith("| `context_settings_by_part.json` | the change of each part of the official judge's score")
    assert "`scripts/run_readouts/context_settings_by_part.py`" in row and "a reading that was not registered" in row
    assert row.endswith("Aggregates only: no task, run or per-task value, and no host |")
    assert "the route through which the runs at the paper's settings reached the network" in row
    for key in ("yield_less_penalty", "paper_settings_minus_main_readings", "route", "runs_by_kind"):
        assert f"`{key}`" in row and f'"{key}"' in json.dumps(readout())
    assert (
        "those for the cost and held-out summary files and for `context_settings_by_part.json` in "
        "`scripts/run_readouts/`; both read run folders that are not in this repository."
    ) in rows[4]


def run_script(tmp_path, out, main=None, paper=None):
    env = dict(os.environ)
    env["READOUT_MAIN_SCORES"] = str(main or tmp_path / "main")
    env["READOUT_PAPER_SCORES"] = str(paper or tmp_path / "paper")
    env["READOUT_TASK_LISTS"] = str(tmp_path / "tasks")
    env["READOUT_SOURCES"] = str(tmp_path / "sources")
    return subprocess.run(
        [sys.executable, str(SCRIPT), str(out)], capture_output=True, text=True, env=env, cwd=tmp_path, check=False
    )


def scored(folder, quality, hidden, extra=0.0):
    """A made-up score file: run score = quality + hidden target + extra (the yield less the penalty)."""
    run = {
        "run_score_0_100": quality + hidden + extra,
        "top_discovery_quality_0_80": quality,
        "hidden_target_recovery_0_10": hidden,
        "yield_bonus_0_10": extra,
        "deterministic_false_claim_penalty_0_10": 0.0,
    }
    (folder / "final").mkdir(parents=True, exist_ok=True)
    (folder / "final" / "final_scoring_result.json").write_text(
        json.dumps({"run_results": [{"run": run}]}), encoding="utf-8"
    )


def made_up_tree(tmp_path, markers, scores=False):
    """Score folders of made-up tasks: markers(task, system) gives the run folders marked at the paper's settings; with
    scores, every run there and in the main readings has a made-up score file."""
    tasks = [f"task_{chr(97 + i // 26)}{chr(97 + i % 26)}" for i in range(32)]
    (tmp_path / "tasks").mkdir()
    (tmp_path / "tasks" / "dev_tasks.txt").write_text("development_task\n", encoding="utf-8")
    for k, task in enumerate(tasks):
        for system in SYSTEMS:
            folder = tmp_path / "paper" / system / task
            for run in markers(task, system):
                (folder / run / "final").mkdir(parents=True)
                (folder / f"{run}.done").write_text("", encoding="utf-8")
                if scores:
                    scored(folder / run, 40.0 + k % 7, 2.5 * (k % 3), 8.0)
        if scores:
            scored(tmp_path / "main" / "baseline" / task / "s0", 44.0 + k % 5, 2.5 * (k % 4), 8.0)
            for run in ("s1", "s2"):
                scored(tmp_path / "main" / "protocol" / task / run, 60.0 + k % 6, 5.0, 9.5)
    (tmp_path / "main").mkdir(exist_ok=True)
    return tasks


def test_script_refuses_an_output_inside_the_score_folders(tmp_path):
    pytest.importorskip("numpy")
    made_up_tree(tmp_path, lambda task, system: ["s3"])
    (tmp_path / "linked").symlink_to(tmp_path / "paper", target_is_directory=True)
    for out in (
        tmp_path / "main" / "out.json",
        tmp_path / "paper" / "protocol" / "out.json",
        tmp_path / "linked" / "out.json",
    ):
        done = run_script(tmp_path, out)
        assert done.returncode == 2 and "outside the score folders" in done.stdout, out
        assert not out.exists()
    done = run_script(tmp_path, "out.json")  # a relative path
    assert done.returncode == 2 and not (tmp_path / "out.json").exists()


def test_script_refuses_a_task_without_exactly_one_marked_run(tmp_path):
    pytest.importorskip("numpy")
    tasks = made_up_tree(tmp_path, lambda task, system: ["s3", "s4"] if task == "task_ab" else ["s3"])
    out = tmp_path / "out.json"
    done = run_script(tmp_path, out)
    assert done.returncode == 2 and "lack exactly one marked run" in done.stdout and not out.exists()
    assert not any(task in done.stdout for task in tasks)
    # a development task among them is refused before any score is read
    (tmp_path / "tasks" / "dev_tasks.txt").write_text(f"{tasks[0]}\n", encoding="utf-8")
    done = run_script(tmp_path, out)
    assert done.returncode == 2 and "held-out tasks" in done.stdout and not out.exists()
    assert not any(task in done.stdout for task in tasks)


def test_script_refuses_route_logs_that_name_no_scored_run(tmp_path):
    pytest.importorskip("numpy")
    tasks = made_up_tree(tmp_path, lambda task, system: ["s3"], scores=True)
    (tmp_path / "route").mkdir()
    lines = [
        "not a line of JSON",
        json.dumps({"run": "check", "host": "example.org", "decision": "refused"}),
        json.dumps({"run": f"baseline {tasks[0]} 3", "host": "example.org", "decision": "refused", "tolerated": True}),
        json.dumps({"run": f"protocol {tasks[1]} 4", "host": "example.org", "decision": "allowed"}),  # an unscored run
    ]
    (tmp_path / "route" / "route_one.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    out = tmp_path / "out.json"
    env_route = {"READOUT_ROUTE_LOGS": str(tmp_path / "route")}
    done = subprocess.run(
        [sys.executable, str(SCRIPT), str(out)],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        check=False,
        env={
            **os.environ,
            **env_route,
            "READOUT_MAIN_SCORES": str(tmp_path / "main"),
            "READOUT_PAPER_SCORES": str(tmp_path / "paper"),
            "READOUT_TASK_LISTS": str(tmp_path / "tasks"),
            "READOUT_SOURCES": str(tmp_path / "sources"),
        },
    )
    assert done.returncode == 2 and "1 request lines of the route's logs name no scored run" in done.stdout
    assert not out.exists() and not any(task in done.stdout for task in tasks)

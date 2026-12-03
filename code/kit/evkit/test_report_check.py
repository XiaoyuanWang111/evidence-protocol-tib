"""Tests for report_check.py (the report check of the evidence protocol): sections are cut as TruthInsightBench cuts
them, mapped to evkit ids conservatively, and checked between the start and the end of a turn: tested findings stay,
the discovery turn removes nothing, the exploratory label sits only on exploratory ids; the continuation turn names
exactly what to fix. The comparison with TruthInsightBench's own validator runs when TIB_DIR names a checkout of
TruthInsightBench (the folder that holds agents/validate_output.py). Run: python3 -m pytest test_report_check.py"""

import json
import os
import re
import secrets
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import report_check as rc  # noqa: E402

VALIDATOR = Path(os.environ.get("TIB_DIR", "TruthInsightBench"), "agents", "validate_output.py")


def lock(f, metric="m"):
    return {"event": "decision_rule_frozen", "finding": f, "metric": metric}


def validated(f, decision="support"):
    return {"event": "validation_executed", "finding": f, "decision": decision, "error": None}


def explored(f):
    return {"event": "exploratory_recorded", "finding": f}


LEDGER = [
    lock("F1"),
    lock("F2"),
    lock("F3"),
    validated("F1"),
    validated("F2", "reject"),
    {"event": "validation_executed", "finding": "F3", "decision": "not_estimable", "error": None},
    explored("F4"),
    explored("F5"),
]


def section(n, fid, title, label="", extra=""):
    files = "validation_result.json" if fid in ("F1", "F2", "F3") else "exploratory.json"
    return (
        f"## Finding {n} ({fid}{label}): {title}\n\n"
        f"Numbers on all units from `output/evidence/{fid}/key_numbers.csv`; result `output/evidence/{fid}/{files}`, "
        f"stability `output/evidence/{fid}/evidence_suite.json`, script `output/validate_and_report.py`.\n{extra}\n"
    )


def report(*sections, tail=""):
    return "# Result\n\nSummary.\n\n" + "".join(sections) + "## Methods\n\nScripts under output/.\n" + tail


BASE = report(
    section(1, "F1", "y rises with x", ", tested"),
    section(2, "F2", "groups differ", ", tested"),
    section(3, "F3", "c1 dominates", ", locked"),
    section(4, "F4", "slopes differ by group", ", exploratory (not separated)"),
)


def snap(text, events=LEDGER):
    return rc.snapshot(text, events)


def validator():
    if not VALIDATOR.exists():
        pytest.skip(f"TruthInsightBench's validator not found at {VALIDATOR} "
                    "(set TIB_DIR to a TruthInsightBench checkout)")
    import importlib.util

    sys.dont_write_bytecode = True  # nothing is written into the vendor tree
    spec = importlib.util.spec_from_file_location("tib_validate_output", VALIDATOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SAMPLE = (
    "# R\n\n## Finding 1: a\nbody 1\n### detail\nmore 1\n## Finding 2: b\nbody 2\n## Discussion\nnot a finding\n"
    "**Finding 3: c**\nbody 3\n## Limitations\nx\n### Finding 2: duplicate weaker heading\nignored\n"
    "#### D4 - a discovery\nbody 4\n"
)


def test_finding_patterns_and_markers_match_the_validator():
    tib = validator()
    assert [p.pattern for p in tib.FINDING_PATTERNS] == [p.pattern for p in rc.FINDING_PATTERNS]
    theirs = [(m["finding_number"], m["line"], m["heading_level"]) for m in tib._finding_markers(SAMPLE)]
    ours = [(m["number"], m["line"], m["level"]) for m in rc._markers(SAMPLE.splitlines())]
    assert theirs == ours and [n for n, _, _ in ours] == [1, 2, 3, 2, 4]


def test_sections_are_cut_like_score_cohort():
    secs = {s["number"]: s for s in rc.finding_sections(SAMPLE)}
    assert secs[1]["lines"] == ["## Finding 1: a", "body 1", "### detail", "more 1"]
    assert secs[2]["lines"] == ["## Finding 2: b", "body 2"]  # the strongest heading, ending at the peer heading
    assert secs[3]["lines"][:2] == ["**Finding 3: c**", "body 3"]  # a bold label runs to the next finding marker
    assert "## Limitations" in secs[3]["lines"] and secs[4]["lines"] == ["#### D4 - a discovery", "body 4"]


def test_mapping_by_paths_heading_and_number():
    s = snap(BASE)
    assert [(x["number"], x["id"], x["how"]) for x in s["sections"]] == [
        (1, "F1", "path"),
        (2, "F2", "path"),
        (3, "F3", "path"),
        (4, "F4", "path"),
    ]
    assert s["tiers"] == {"F1": "tested", "F2": "tested", "F3": "locked", "F4": "exploratory", "F5": "exploratory"}
    tie = "## Finding 2 (F5): merged\nsee output/evidence/F2/a.json and output/evidence/F5/b.json\n"
    assert snap(tie)["sections"][0]["id"] == "F5"  # a tie goes to the id the heading names
    tie = "## Finding 2: merged\nsee output/evidence/F2/a.json and output/evidence/F5/b.json\n"
    assert snap(tie)["sections"][0]["id"] == "F2"  # then to F<n>
    tie = "## Finding 3: merged\nsee output/evidence/F2/a.json and output/evidence/F5/b.json\n"
    x = snap(tie)["sections"][0]
    assert x["id"] is None and x["how"] == "ambiguous" and x["candidates"] == ["F2", "F5"]
    assert snap("## Finding 1 (F4): no paths\ntext\n")["sections"][0]["how"] == "heading"
    assert snap("## Finding 1: only tokens\nF5 and F5 again, F1 once\n")["sections"][0]["id"] == "F5"
    unknown = snap("## Finding 1: unknown\noutput/evidence/F9/x.json\n")["sections"][0]
    assert unknown["id"] is None and unknown["how"] == "none"  # ids outside the ledger do not count


def test_a_tested_finding_must_stay():
    start = snap(BASE)
    replaced = BASE.replace(section(2, "F2", "groups differ", ", tested"),
                            section(2, "F5", "narrower group contrast", ", exploratory (not separated)"))
    out = rc.check(start, snap(replaced))
    assert not out["passed"] and [(v["rule"], v["kind"], v["id"], v["number"]) for v in out["violations"]] == [
        ("a", "missing", "F2", 2)
    ]
    assert out["violations"][0]["decision"] == "reject"
    narrowed = BASE.replace("groups differ", "groups differ only at high x (narrowed)")
    assert rc.check(start, snap(narrowed))["passed"]
    # renumbered, still there: fine
    moved = report(
        section(1, "F2", "groups differ", ", tested"),
        section(2, "F1", "y rises with x", ", tested"),
        section(3, "F3", "c1 dominates", ", locked"),
    )
    out = rc.check(start, snap(moved))
    assert out["passed"] and out["renumbered"] == {"F1": [1, 2], "F2": [2, 1]}
    # the locked-only F3 and the exploratory F4 may go in a review turn (not in the discovery turn)
    assert rc.check(start, snap(report(section(1, "F1", "a"), section(2, "F2", "b"))))["passed"]


def test_a_merged_tested_finding_is_missing():
    merged = report(
        section(1, "F1", "y rises with x", extra="It also covers output/evidence/F2/validation_result.json."),
        section(2, "F4", "slopes", ", exploratory (not separated)"),
    )
    out = rc.check(snap(BASE), snap(merged))
    assert [(v["id"], v["kind"]) for v in out["violations"]] == [("F2", "missing")]


def test_withdrawn_circular_finding_in_the_referee_turn():
    start = snap(BASE)
    block = (
        "## Withdrawn tested findings\n\nF2 (tested) was circular: its groups were defined from y. Held-out result: "
        "reject, see output/evidence/F2/validation_result.json.\n\n"
    )
    after = report(
        section(1, "F1", "y rises with x", ", tested"),
        section(2, "F3", "c1 dominates", ", locked"),
        section(3, "F4", "slopes", ", exploratory (not separated)"),
        tail=block,
    )
    end = snap(after)
    assert end["withdrawn"] == {"ids": ["F2"], "with_result": ["F2"]}
    out = rc.check(start, end, referee_text="Finding 2 is circular: the grouping was fitted on y.")
    assert out["passed"] and out["withdrawn_circular"] == ["F2"]
    out = rc.check(start, end, referee_text="Finding 2 is refuted on new units.")
    assert [v["kind"] for v in out["violations"]] == ["withdrawn_not_circular"]
    out = rc.check(start, end)  # self-review: no withdrawal of a tested finding
    assert [v["kind"] for v in out["violations"]] == ["withdrawn_outside_referee_turn"]
    no_result = after.replace("see output/evidence/F2/validation_result.json", "see output/evidence/F2/notes.md")
    out = rc.check(start, snap(no_result), referee_text="circular")
    assert [v["kind"] for v in out["violations"]] == ["withdrawn_without_result"]


def test_withdrawn_block_inside_a_finding_section_is_cut_out():
    text = report(
        section(1, "F1", "y rises with x", ", tested"),
        section(
            2,
            "F4",
            "slopes",
            ", exploratory (not separated)",
            extra="### Withdrawn tested findings\nF2: circular; output/evidence/F2/validation_result.json, "
            "output/evidence/F2/a.csv, output/evidence/F2/b.csv, output/evidence/F2/c.csv\n",
        ),
    )
    s = snap(text)  # without the cut, F2's four links would outnumber F4's three
    assert [x["id"] for x in s["sections"]] == ["F1", "F4"] and s["withdrawn"]["ids"] == ["F2"]


def test_discovery_turn_keeps_every_finding():
    start = snap(BASE)
    new = section(5, "F5", "a new structure", ", exploratory (not separated)")
    added = BASE.replace("## Methods", new + "## Methods")
    assert rc.check(start, snap(added), discovery=True)["passed"]
    dropped = report(
        section(1, "F1", "y rises with x", ", tested"),
        section(2, "F2", "groups differ", ", tested"),
        section(3, "F3", "c1 dominates", ", locked"),
        section(4, "F5", "a new structure", ", exploratory (not separated)"),
    )
    out = rc.check(start, snap(dropped), discovery=True)
    assert [(v["rule"], v["id"], v["tier"]) for v in out["violations"]] == [("b", "F4", "exploratory")]
    assert rc.check(start, snap(dropped))["passed"]  # outside the discovery turn an exploratory finding may go


def test_labels_follow_the_ledger():
    wrong = BASE.replace("(F2, tested)", "(F2, exploratory (not separated))")
    out = rc.check(snap(""), snap(wrong))
    assert [(v["rule"], v["kind"], v["id"]) for v in out["violations"]] == [("c", "label_on_tested", "F2")]
    wrong = BASE.replace("(F3, locked)", "(F3, Exploratory - not separated)")
    assert [v["kind"] for v in rc.check(snap(""), snap(wrong))["violations"]] == ["label_on_locked"]
    body = BASE.replace(
        "script `output/validate_and_report.py`.\n\n## Finding 3",
        "script `output/validate_and_report.py`.\nMore.\nMore.\nNew numbers on all units after the test: "
        "exploratory (not separated).\n\n## Finding 3",
    )
    assert rc.check(snap(""), snap(body))["passed"]  # in the body, below the first lines: fine
    bare = BASE.replace("(F4, exploratory (not separated))", "(F4)")
    out = rc.check(snap(""), snap(bare))
    assert out["passed"] and [w["kind"] for w in out["warnings"]] == ["exploratory_without_label"]


def test_unmapped_and_ambiguous_sections_never_fail():
    start = snap(BASE)
    vague = report(
        section(1, "F1", "y rises with x", ", tested"),
        "## Finding 2: groups differ (no records cited)\nThe contrast holds.\n\n",
        "## Finding 3: merged\nsee output/evidence/F2/a.json and output/evidence/F4/b.json\n\n",
    )
    end = snap(vague)
    out = rc.check(start, end, discovery=True)
    assert end["sections"][1]["how"] == "none" and end["sections"][2]["how"] == "ambiguous"
    assert out["unmapped_sections"] == [2, 3]
    # F2 and F4 are candidates of the ambiguous section: warnings; F3 is nowhere: a violation in the discovery turn
    assert [(v["rule"], v["id"], v["kind"]) for v in out["violations"]] == [("b", "F3", "missing")]
    assert sorted(w["id"] for w in out["warnings"] if w["kind"] == "unresolved") == ["F2", "F4"]
    out = rc.check(snap("## Finding 1: no ids\ntext\n"), snap(BASE), discovery=True)
    assert out["passed"] and out["warnings"][0]["kind"] == "unmapped_at_start"


def test_fix_prompt_lists_exactly_what_to_fix():
    start = snap(BASE)
    end = snap(
        report(
            section(1, "F1", "y rises with x", ", exploratory (not separated)"),
            section(2, "F5", "narrower", ", exploratory (not separated)"),
            section(3, "F3", "c1 dominates", ", locked"),
        )
    )
    out = rc.check(start, end, referee_text="F2 refuted")
    text = rc.fix_prompt(out, referee_turn=True)
    assert text.startswith("Continue the same task. A check of output/Result.md")
    assert text.count("\n- ") == 2  # F2 missing and F1 labelled exploratory; F4 may go outside the discovery turn
    assert "F2 is a tested finding (locked and validated, held-out decision: reject)" in text and "Finding 2" in text
    assert 'ev.final_numbers("F2", ...)' in text and "Withdrawn tested findings" in text
    assert 'Finding 1 is labelled "exploratory (not separated)", but its id F1 is a tested finding' in text
    assert "Withdrawn tested findings" not in rc.fix_prompt(rc.check(start, end))  # only in the referee turn
    f4 = section(4, "F4", "slopes differ by group", ", exploratory (not separated)")
    out = rc.check(start, snap(BASE.replace(f4, "")), discovery=True)
    assert "add new findings only into free places" in rc.fix_prompt(out)


def test_ledger_is_read_from_the_service_then_the_mirror(tmp_path):
    ledger = tmp_path / "root.jsonl"
    name = "evkit-rc-test-" + secrets.token_hex(6)
    proc = subprocess.Popen(
        [sys.executable, str(HERE / "evkit_ledgerd.py"), "--socket", name, "--out", str(ledger)],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        proc.stdout.readline()
        import socket

        for e in LEDGER:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                s.connect("\0" + name)
                s.sendall((json.dumps({"op": "append", "event": e}) + "\n").encode())
                s.recv(1024)
        mirror = tmp_path / "mirror.jsonl"
        mirror.write_text(json.dumps(explored("F7")) + "\n")
        events, source = rc.read_ledger(name, mirror, None)
        assert source == "service" and [e["finding"] for e in events] == [e["finding"] for e in LEDGER]
        events, source = rc.read_ledger("evkit-no-such-socket", mirror, None)
        assert source == "mirror" and events[0]["finding"] == "F7"
        assert rc.read_ledger(None, None, tmp_path / "missing.jsonl") == ([], "none")
    finally:
        proc.kill()
        proc.wait()


def test_command_line_prints_the_map(tmp_path):
    out = tmp_path / "output" / "evidence"
    out.mkdir(parents=True)
    (out / "event_ledger.jsonl").write_text("".join(json.dumps(e) + "\n" for e in LEDGER))
    (tmp_path / "output" / "Result.md").write_text(BASE)
    done = subprocess.run(
        [sys.executable, "-B", str(HERE / "report_check.py"), "--workspace", str(tmp_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    shown = json.loads(done.stdout)
    assert shown["ledger_source"] == "workspace" and [s["id"] for s in shown["sections"]] == ["F1", "F2", "F3", "F4"]

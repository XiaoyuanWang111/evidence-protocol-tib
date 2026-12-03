"""Tests for the validation-result item of the records line: the records line of a finding whose last error-free
validation counted as separated also cites that validation's own result record,
output/evidence/F<k>/validation_result.json, unless the section already cites it by path; a finding that is not
separated never gets it. The records core is one text in evkit.py, report_check.py and the records-line tool
code/tools/records_line.py (RECORDS_LINE), and it is the core of the first form of the tool,
code/tools/records_line_first_form.py (RECORDS_LINE_FIRST_FORM), with exactly the five lines of the item.
Synthetic data only. Run: python3 -m pytest test_records_line_validation_result.py"""

import difflib
import hashlib
import importlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
TOOL = Path(os.environ.get("RECORDS_LINE", HERE.parent.parent / "tools" / "records_line.py"))
FIRST_FORM_TOOL = Path(os.environ.get("RECORDS_LINE_FIRST_FORM",
                                       HERE.parent.parent / "tools" / "records_line_first_form.py"))
TOOL_SHA = "602e4d842265f8c2bc429bcaf46ff64d5022e45b891eb3cf0a053d1593e533f7"
FIRST_FORM_SHA = "989f9f6908f1b07bd97c11c3ce52088aa6eb2b8c84e282ca185c7d76fa4843be"
RESULT_LINES = [  # the records core against the first form's: these lines, nothing else
    '-            entry.update(status=status, items=code + rep)',
    '+            res = "evidence/%s/validation_result.json" % fid  # the separated validation\'s own result record',
    '+            res = [res] if (status == "separated" and res in files and res not in text) else []',
    '+            if res:',
    '+                parts.append("validation result `output/%s`" % res[0])',
    '+            entry.update(status=status, items=code + res + rep)',
]


def core_block(path):
    text = Path(path).read_text(encoding="utf-8")
    return text[text.index("\n# --- records core begin"): text.index("\n# --- records core end")]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture()
def ev(tmp_path, monkeypatch):
    monkeypatch.setenv("EVKIT_OUTPUT", str(tmp_path / "output"))
    monkeypatch.setenv("EVKIT_MIRROR", str(tmp_path / "runtime" / "evkit_mirror.jsonl"))
    monkeypatch.delenv("EVKIT_LEDGER_SOCKET", raising=False)
    sys.path.insert(0, str(HERE))
    import evkit

    return importlib.reload(evkit)


# the records core: one text, the first form's plus the five lines of the item ------------------------------------------


def test_records_core_is_identical_in_evkit_report_check_and_the_tool():
    if not TOOL.exists():
        pytest.skip("records_line.py not given (RECORDS_LINE)")
    assert sha(TOOL) == TOOL_SHA
    blocks = {p: core_block(p) for p in (HERE / "evkit.py", HERE / "report_check.py", TOOL)}
    assert len(set(blocks.values())) == 1, list(blocks)
    assert "def apply_records(" in blocks[TOOL] and "# the separated validation's own result record" in blocks[TOOL]


def test_core_is_the_first_form_core_plus_exactly_the_item_lines():
    old_path = FIRST_FORM_TOOL
    if not old_path.exists():
        pytest.skip(f"{old_path} not found")
    assert sha(FIRST_FORM_TOOL) == FIRST_FORM_SHA
    old, new = core_block(old_path), core_block(HERE / "evkit.py")
    diff = [l for l in difflib.unified_diff(old.splitlines(), new.splitlines(), lineterm="", n=0)
            if l[:1] in "+-" and not l.startswith(("+++", "---"))]
    assert sorted(diff) == sorted(RESULT_LINES)


def test_marker(ev):
    assert ev.MARKER == "evkit.validate.records"
    assert ev._TESTED_CORE_MINIMUM == 3 and ev._SPLITTABLE_UNITS == 8  # the rules of the protocol's kit


# finalize writes the validation-result item where it belongs -----------------------------------------------------------

SPLIT = '''# output/split_units.py -- writes output/evidence/split_manifest_main.json
import evkit as ev
ev.split([f"u{u:02d}" for u in range(30)], holdout_fraction=0.3, seed=0, unit_description="synthetic unit")
'''

ANALYSIS = '''# output/lock_and_validate.py -- writes output/evidence/F1/ ... F4/
import random
import evkit as ev
rng = random.Random(21)
data = [(f"u{u:02d}", x, 0.5 * x + rng.gauss(0, 1)) for u in range(30) for x in (rng.gauss(0, 1) for _ in range(4))]
def slope(rows):
    xs, ys = [r[1] for r in rows], [r[2] for r in rows]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
def mean_y(rows):
    return sum(r[2] for r in rows) / len(rows)
s = ev.load_split()
ev.lock("F1", "y rises with x", "slope", ">", 0.0)
ev.lock("F2", "the mean of y is above -5", "mean", ">", -5.0)
ev.lock("F3", "y spreads", "spread", ">", -5.0)
ev.validate("F1", lambda ids: slope([r for r in data if r[0] in set(ids)]), s.holdout_ids)
ev.validate("F2", 1.0)  # a value computed outside evkit.validate: recorded, not separated
units = [r[0] for r in data]
ev.evidence_suite("F1", slope, data, units=units, pipeline=lambda seed: slope(data), variants={"mean": mean_y})
ev.evidence_suite("F2", mean_y, data, units=units, pipeline=lambda seed: mean_y(data))
ev.exploratory("F4", "y has a positive mean", mean_y, data, units=units)
ev.evidence_suite("F4", mean_y, data, units=units, pipeline=lambda seed: mean_y(data))
'''

F1_TEXT = "The held-out result is in this finding's validation record."
REPORT = f"""# Result

## Finding 1 (F1): y rises with x
{F1_TEXT}

## Finding 2 (F2): the mean of y
A value computed outside the held-out step; its validation record says it is not separated.

## Finding 3 (F4): exploratory (not separated)
Record `output/evidence/F4/exploratory.json`.

## Methods
Scripts under output/.
"""

CODE = "code `output/evidence/evkit.py`, `output/split_units.py`, `output/lock_and_validate.py`"
ITEM_F1 = "; validation result `output/evidence/F1/validation_result.json`"
LINE_F1_FIRST_FORM = f"Records (evkit): {CODE}; replication `output/evidence/F1/replication_full_pipeline.json`."
LINE_F1 = f"Records (evkit): {CODE}{ITEM_F1}; replication `output/evidence/F1/replication_full_pipeline.json`."
LINE_F2 = "Records (evkit): replication `output/evidence/F2/replication_full_pipeline.json`."
LINE_F4 = "Records (evkit): replication `output/evidence/F4/replication_full_pipeline.json`."


@pytest.fixture()
def run(tmp_path, monkeypatch):
    """A small run: the scripts live under output/ and run with python3, as the protocol asks."""
    out = tmp_path / "output"
    out.mkdir()
    env = {**os.environ, "EVKIT_OUTPUT": str(out), "EVKIT_MIRROR": str(tmp_path / "runtime" / "evkit_mirror.jsonl"),
           "PYTHONPATH": str(HERE), "PYTHONDONTWRITEBYTECODE": "1"}
    env.pop("EVKIT_LEDGER_SOCKET", None)
    for name, text in (("split_units.py", SPLIT), ("lock_and_validate.py", ANALYSIS)):
        (out / name).write_text(text)
        subprocess.run([sys.executable, str(out / name)], cwd=tmp_path, env=env, check=True, capture_output=True)
    (out / "evidence").mkdir(exist_ok=True)
    shutil.copy2(HERE / "evkit.py", out / "evidence" / "evkit.py")  # the adapter copies it before finalize
    (out / "Result.md").write_text(REPORT)
    monkeypatch.setenv("EVKIT_OUTPUT", str(out))
    monkeypatch.setenv("EVKIT_MIRROR", env["EVKIT_MIRROR"])
    monkeypatch.delenv("EVKIT_LEDGER_SOCKET", raising=False)

    def finalize():
        r = subprocess.run([sys.executable, "-c", "import evkit; print(evkit.finalize())"], cwd=tmp_path, env=env,
                           check=True, capture_output=True, text=True)
        return r.stdout.strip().splitlines()[-1]

    return out, finalize


def records(text):
    return [line for line in text.splitlines() if line.startswith("Records (evkit):")]


def test_the_records_say_what_the_fixture_needs(run):
    out, _finalize = run
    e = out / "evidence"
    f1, f2 = (json.loads((e / f / "validation_result.json").read_text()) for f in ("F1", "F2"))
    assert f1["separated"] is True and f2["separated"] is False  # F2 has a result record, but is not separated
    assert not (e / "F3" / "validation_result.json").exists() and not (e / "F4" / "validation_result.json").exists()
    for f in ("F1", "F2", "F4"):
        assert (e / f / "replication_full_pipeline.json").exists()


def test_a_separated_finding_whose_section_does_not_cite_its_result_gets_the_item(run, ev):
    out, finalize = run
    version = finalize()
    text = (out / "Result.md").read_text()
    assert records(text) == [LINE_F1, LINE_F2, LINE_F4]
    assert LINE_F1.replace(ITEM_F1, "") == LINE_F1_FIRST_FORM  # the item is the only difference from the first form
    assert "validation_result.json" not in LINE_F2  # not separated: never the item, though its record exists
    assert version == hashlib.sha256((out / "Result.md").read_bytes()).hexdigest()
    receipt = json.loads((out / "evidence" / "F1" / "validation_receipt.json").read_text())
    assert receipt["final_asserted_version_id"] == version
    assert receipt["participant_execution_receipt_marker"] == "evkit.validate.records"
    written = [e for e in ev._ledger() if e["event"] == "records_lines_written"]
    assert written[-1]["lines"] == {"1": LINE_F1, "2": LINE_F2, "3": LINE_F4}
    assert ev.records_line("F1") == LINE_F1 and ev.records_line("F2") == LINE_F2 and ev.records_line("F3") is None
    entries = {e["id"]: e for e in ev.records_line()}
    assert entries["F1"]["status"] == "separated" and "evidence/F1/validation_result.json" in entries["F1"]["items"]
    assert entries["F2"]["status"] == "not_separated" and entries["F2"]["items"] == [
        "evidence/F2/replication_full_pipeline.json"]
    before = (out / "Result.md").read_bytes()
    assert finalize() == version and (out / "Result.md").read_bytes() == before  # a second finalize changes nothing


@pytest.mark.parametrize("cite, item", [
    ("`output/evidence/F1/validation_result.json`", False),  # cited by path: no item
    ("evidence/F1/validation_result.json", False),  # by path without output/: no item
    ("its validation_result.json", True),  # the bare file name is not a path: the item is written
    ("`output/evidence/F1/validation_receipt.json`", True),  # another record of the finding: the item is written
])
def test_the_item_is_left_out_only_when_the_section_cites_the_result_by_path(run, cite, item):
    out, finalize = run
    (out / "Result.md").write_text(REPORT.replace(F1_TEXT, f"The held-out result: {cite}."))
    finalize()
    lines = records((out / "Result.md").read_text())
    assert lines == [LINE_F1 if item else LINE_F1_FIRST_FORM, LINE_F2, LINE_F4]


def test_a_finding_that_is_not_separated_never_gets_the_item(run):
    out, finalize = run
    report = REPORT.replace("## Finding 2 (F2): the mean of y\n", "## Finding 2 (F2): the mean of y\nSee "
                            "`output/evidence/F2/replication_full_pipeline.json`.\n")
    for text in (REPORT, report):
        (out / "Result.md").write_text(text)
        finalize()
        new = (out / "Result.md").read_text()
        assert "F2/validation_result.json" not in new
        assert [l for l in records(new) if "F2" in l] == ([LINE_F2] if text == REPORT else [])


def test_a_first_form_line_is_rewritten_with_the_item(run):
    """A line without the item (as the first form writes it, or edited by hand) is replaced by finalize."""
    out, finalize = run
    version = finalize()
    good = (out / "Result.md").read_text()
    (out / "Result.md").write_text(good.replace(LINE_F1, LINE_F1_FIRST_FORM))
    assert finalize() == version and (out / "Result.md").read_text() == good


def test_report_check_records_rule_expects_the_item(run, ev):
    out, finalize = run
    sys.path.insert(0, str(HERE))
    import report_check as rc

    rc = importlib.reload(rc)
    led = out / "evidence" / "event_ledger.jsonl"

    def state():
        evs, _src = rc.read_ledger(None, None, led)
        return rc.snapshot((out / "Result.md").read_text(), evs, output_dir=out)

    finalize()
    s1 = state()
    assert s1["records"]["expected"] == {"1": LINE_F1, "2": LINE_F2, "3": LINE_F4}
    assert rc.check(s1, s1, records=True)["passed"] is True
    text = (out / "Result.md").read_text()
    (out / "Result.md").write_text(text.replace(LINE_F1, LINE_F1_FIRST_FORM))  # the item removed: stale
    s2 = state()
    assert [(v["kind"], v["number"]) for v in rc.check(s1, s2, records=True)["violations"]
            if v["rule"] == "records"] == [("stale", 1)]
    (out / "Result.md").write_text(text.replace(LINE_F2, LINE_F2[:-1] + "; validation result "
                                                "`output/evidence/F2/validation_result.json`."))
    s3 = state()  # the item on a finding that is not separated: stale
    assert [(v["kind"], v["number"]) for v in rc.check(s1, s3, records=True)["violations"]
            if v["rule"] == "records"] == [("stale", 2)]


# the kit's report equals the records-line tool's ---------------------------------------------------------------------


def test_tool_gives_the_kit_report(run):
    if not TOOL.exists():
        pytest.skip("records_line.py not given (RECORDS_LINE)")
    out, finalize = run
    tool = load(TOOL, "records_line_ref")
    report, evs, files, read_json = tool.load_output(str(out))
    converted, entries = tool.apply_records(report, evs, files, read_json)
    finalize()
    assert (out / "Result.md").read_text(encoding="utf-8") == converted
    assert [e["line"] for e in entries if e["line"]] == [LINE_F1, LINE_F2, LINE_F4]
    report2, evs2, files2, read_json2 = tool.load_output(str(out))
    assert tool.apply_records(report2, evs2, files2, read_json2)[0] == report2  # idempotent on the kit's report


def test_where_sections_cite_their_results_the_kit_gives_the_first_form_report(run):
    """Every separated section cites its validation_result.json by path: the item adds nothing, and the kit's report
    is the one the first form of the tool gives."""
    if not FIRST_FORM_TOOL.exists():
        pytest.skip("records_line_first_form.py not given (RECORDS_LINE_FIRST_FORM)")
    out, finalize = run
    (out / "Result.md").write_text(REPORT.replace(F1_TEXT, "Held-out result `output/evidence/F1/validation_result.json`."))
    tool = load(FIRST_FORM_TOOL, "records_line_first_form_ref")
    report, evs, files, read_json = tool.load_output(str(out))
    converted, _entries = tool.apply_records(report, evs, files, read_json)
    finalize()
    assert (out / "Result.md").read_text(encoding="utf-8") == converted
    assert records(converted) == [LINE_F1_FIRST_FORM, LINE_F2, LINE_F4]

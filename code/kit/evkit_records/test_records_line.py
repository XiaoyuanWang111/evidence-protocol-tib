"""Tests for the records line: finalize() writes the records line of every finding section into output/Result.md
before the report's hash is taken; the report check's records rule (only with records=True, only once finalize has
run); the records core is one text in evkit.py, report_check.py and the records-line tool code/tools/records_line.py
(RECORDS_LINE); the kit's line equals the tool's line on the same records; this kit's protocol text is the protocol
kit's text plus one sentence. Synthetic data only. Run: python3 -m pytest test_records_line.py"""

import hashlib
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
RECORDS_LINE = Path(os.environ.get("RECORDS_LINE", HERE.parent.parent / "tools" / "records_line.py"))
PROTOCOL_BASE, PROTOCOL_FINAL = HERE.parent / "evkit" / "EVIDENCE_PROTOCOL.md", HERE / "EVIDENCE_PROTOCOL.md"


@pytest.fixture()
def ev(tmp_path, monkeypatch):
    monkeypatch.setenv("EVKIT_OUTPUT", str(tmp_path / "output"))
    monkeypatch.setenv("EVKIT_MIRROR", str(tmp_path / "runtime" / "evkit_mirror.jsonl"))
    monkeypatch.delenv("EVKIT_LEDGER_SOCKET", raising=False)
    sys.path.insert(0, str(HERE))
    import evkit

    return importlib.reload(evkit)


def core_block(path):
    text = Path(path).read_text(encoding="utf-8")
    return text[text.index("\n# --- records core begin"): text.index("\n# --- records core end")]


# the records core is one piece of code ------------------------------------------------------------------------------


def test_records_core_is_identical_in_all_copies():
    blocks = {p: core_block(p) for p in (HERE / "evkit.py", HERE / "report_check.py")}
    if RECORDS_LINE.exists():
        blocks[RECORDS_LINE] = core_block(RECORDS_LINE)
    assert len(set(blocks.values())) == 1, list(blocks)
    assert "def apply_records(" in blocks[HERE / "evkit.py"]  # the block is the code, not its mention in a docstring
    if RECORDS_LINE.exists():
        assert hashlib.sha256(RECORDS_LINE.read_bytes()).hexdigest().startswith("602e4d842265f8c2")


def test_marker(ev):
    assert ev.MARKER == "evkit.validate.records"
    assert ev._TESTED_CORE_MINIMUM == 3 and ev._SPLITTABLE_UNITS == 8  # the rules of the protocol's kit


def test_no_code_of_other_kit_builds_comes_along():
    text = (HERE / "evkit.py").read_text(encoding="utf-8")
    for name in ("def plain_block", "def main_phenomena", "def kit_records", "method_variants_skipped",
                 "leave_one_out_skipped", "replication_not_run", "FACTS_PREFIX", "RC_SWITCHES", "_rc_rows",
                 "evidence_index_", "coverage_state"):
        assert name not in text, name
    rc = (HERE / "report_check.py").read_text(encoding="utf-8")
    for name in ("LEAD_LIMIT", "def main_phenomena", "blocks: bool", "coverage", "FACTS_PREFIX"):
        assert name not in rc, name


# finalize writes the records line before the hash --------------------------------------------------------------------

SPLIT = '''# output/split_units.py -- writes output/evidence/split_manifest_main.json
import evkit as ev
ev.split([f"u{u:02d}" for u in range(30)], holdout_fraction=0.3, seed=0, unit_description="synthetic unit")
'''

ANALYSIS = '''# output/lock_and_validate.py -- writes output/evidence/F1/ ... and F4/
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
units = [r[0] for r in data]
ev.evidence_suite("F1", slope, data, units=units, pipeline=lambda seed: slope(data), variants={"mean": mean_y})
ev.exploratory("F4", "y has a positive mean", mean_y, data, units=units)
ev.evidence_suite("F4", mean_y, data, units=units, pipeline=lambda seed: mean_y(data))
'''

REPORT = """# Result

## Finding 1 (F1): y rises with x
Held-out result `output/evidence/F1/validation_result.json`.

## Finding 2 (F2): the mean of y
A locked rule without a held-out result yet.

## Finding 3 (F4): exploratory (not separated)
Record `output/evidence/F4/exploratory.json`.

## Methods
Scripts under output/.
"""

LINE_F1 = ("Records (evkit): code `output/evidence/evkit.py`, `output/split_units.py`, `output/lock_and_validate.py`; "
           "replication `output/evidence/F1/replication_full_pipeline.json`.")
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


def section(text, heading):
    lines = text.splitlines()
    i = lines.index(heading)
    j = next((k for k in range(i + 1, len(lines)) if lines[k].startswith("## ")), len(lines))
    return lines[i:j]


def test_finalize_writes_the_records_line_before_the_hash(run, ev):
    out, finalize = run
    version = finalize()
    text = (out / "Result.md").read_text()
    assert LINE_F1 in section(text, "## Finding 1 (F1): y rises with x")
    assert not [l for l in section(text, "## Finding 2 (F2): the mean of y") if l.startswith("Records (evkit):")]
    f4 = section(text, "## Finding 3 (F4): exploratory (not separated)")
    assert LINE_F4 in f4 and not [l for l in f4 if "evkit.py" in l]  # exploratory: never the split or validation code
    assert version == hashlib.sha256((out / "Result.md").read_bytes()).hexdigest()
    receipt = json.loads((out / "evidence" / "F1" / "validation_receipt.json").read_text())
    assert receipt["final_asserted_version_id"] == version
    assert receipt["participant_execution_receipt_marker"] == "evkit.validate.records"
    nested = json.loads((out / "evidence" / "F1" / "validation_result.json").read_text())["receipt"]
    assert nested["final_asserted_version_id"] == version
    written = [e for e in ev._ledger() if e["event"] == "records_lines_written"]
    assert written and written[-1]["lines"] == {"1": LINE_F1, "3": LINE_F4} and written[-1]["changed"] is True
    final = [e for e in ev._ledger() if e["event"] == "final_asserted"]
    assert final[-1]["version"] == version
    assert ev.records_line("F1") == LINE_F1 and ev.records_line("F2") is None and ev.records_line("F4") == LINE_F4
    before = (out / "Result.md").read_bytes()
    assert finalize() == version and (out / "Result.md").read_bytes() == before  # a second finalize changes nothing
    again = [e for e in ev._ledger() if e["event"] == "records_lines_written"]
    assert again[-1]["changed"] is False


def test_original_report_is_kept_line_for_line(run):
    out, finalize = run
    finalize()
    new = (out / "Result.md").read_text().splitlines()
    it = iter(new)
    assert all(any(o == n for n in it) for o in REPORT.splitlines())  # the original is an ordered subsequence
    assert sorted(set(new) - set(REPORT.splitlines())) == sorted([LINE_F1, LINE_F4])
    assert len(new) == len(REPORT.splitlines()) + 4  # two lines, each with one blank line before it


def test_without_evkit_py_next_to_the_records_no_line_cites_it(run):
    """Without evkit.py next to the records when finalize runs, no line cites it."""
    out, finalize = run
    (out / "evidence" / "evkit.py").unlink()
    finalize()
    text = (out / "Result.md").read_text()
    assert "evkit.py" not in text
    assert ("Records (evkit): code `output/split_units.py`, `output/lock_and_validate.py`; replication "
            "`output/evidence/F1/replication_full_pipeline.json`.") in text


def test_an_edited_or_removed_line_is_rewritten_by_finalize(run):
    out, finalize = run
    version = finalize()
    good = (out / "Result.md").read_text()
    (out / "Result.md").write_text(good.replace(LINE_F1, LINE_F1.replace("`output/split_units.py`, ", "")))
    assert finalize() == version and (out / "Result.md").read_text() == good
    (out / "Result.md").write_text(good.replace("\n\n" + LINE_F4, ""))  # the line and the blank line before it
    assert finalize() == version and (out / "Result.md").read_text() == good
    (out / "Result.md").write_text(good.replace("\n" + LINE_F4, ""))  # the line only: its blank line stays behind
    finalize()
    again = (out / "Result.md").read_text()
    assert again.replace("\n\n\n## Methods", "\n\n## Methods") == good and again.count(LINE_F4) == 1


def test_crlf_report_gets_no_line_and_finalize_still_stamps(run, ev):
    out, finalize = run
    (out / "Result.md").write_bytes(REPORT.replace("\n", "\r\n").encode())
    version = finalize()
    assert b"Records (evkit)" not in (out / "Result.md").read_bytes()
    assert version == hashlib.sha256((out / "Result.md").read_bytes()).hexdigest()
    problems = [e for e in ev._ledger() if e["event"] == "finalize_problems"]
    assert problems and "CRLF" in problems[-1]["problems"][0]


def test_final_statements_leave_the_report_alone(run, ev):
    out, _finalize = run
    version = ev.finalize({"F1": "y rises with x"})
    assert (out / "Result.md").read_text() == REPORT
    assert not [e for e in ev._ledger() if e["event"] == "records_lines_written"]
    assert len(version) == 64


# the report check's records rule ------------------------------------------------------------------------------------


def test_report_check_records_rule(run, ev):
    out, finalize = run
    sys.path.insert(0, str(HERE))
    import report_check as rc

    rc = importlib.reload(rc)
    led = out / "evidence" / "event_ledger.jsonl"

    def state():
        evs, _src = rc.read_ledger(None, None, led)
        return rc.snapshot((out / "Result.md").read_text(), evs, output_dir=out)

    s0 = state()  # before finalize: not checked
    assert s0["records"]["finalized"] is False
    assert not [v for v in rc.check(s0, s0, records=True)["violations"] if v["rule"] == "records"]
    finalize()
    s1 = state()
    assert s1["records"]["expected"]["1"] == LINE_F1 and s1["records"]["present"]["1"] == [LINE_F1]
    assert s1["records"]["expected"]["2"] is None and s1["records"]["present"]["2"] == []
    assert rc.check(s1, s1, records=True)["passed"] is True
    text = (out / "Result.md").read_text()
    (out / "Result.md").write_text(text.replace(LINE_F1, LINE_F1.replace("`output/split_units.py`, ", "")))
    s2 = state()
    v2 = [v for v in rc.check(s1, s2, records=True)["violations"] if v["rule"] == "records"]
    assert [(v["kind"], v["number"]) for v in v2] == [("stale", 1)]
    prompt = rc.fix_prompt(rc.check(s1, s2, records=True))
    assert "evkit.finalize()" in prompt and "Records (evkit):" in prompt and prompt.count("\n- ") == 1
    (out / "Result.md").write_text(text.replace("\n" + LINE_F1, ""))
    s3 = state()
    assert [(v["kind"], v["number"]) for v in rc.check(s1, s3, records=True)["violations"]
            if v["rule"] == "records"] == [("missing", 1)]
    assert not [v for v in rc.check(s1, s3)["violations"] if v["rule"] == "records"]  # only with records=True
    (out / "Result.md").write_text(text.replace("A locked rule without a held-out result yet.",
                                                "A locked rule without a held-out result yet.\n\n" + LINE_F4))
    s4 = state()  # a records line where none belongs
    assert [(v["kind"], v["number"]) for v in rc.check(s1, s4, records=True)["violations"]
            if v["rule"] == "records"] == [("stale", 2)]


def test_snapshot_and_check_without_the_records_arguments_are_unchanged(run):
    """Called as snapshot(text, events) and check(start, end, ...), as the protocol's adapter calls them, the result
    has no records part and no records rule, and is otherwise the same."""
    out, finalize = run
    finalize()
    sys.path.insert(0, str(HERE))
    import report_check as rc

    rc = importlib.reload(rc)
    evs, _src = rc.read_ledger(None, None, out / "evidence" / "event_ledger.jsonl")
    text = (out / "Result.md").read_text()
    plain, full = rc.snapshot(text, evs), rc.snapshot(text, evs, output_dir=out)
    assert "records" not in plain and {k: v for k, v in full.items() if k != "records"} == plain
    assert rc.check(plain, plain) == rc.check(full, full, records=True) == rc.check(full, full)


# the kit's line equals the records-line tool's line ------------------------------------------------------------------


def test_records_line_tool_gives_the_kit_report(run):
    """The records-line tool (code/tools/records_line.py, the same core) reads the same records and gives the same
    report."""
    if not RECORDS_LINE.exists():
        pytest.skip("records_line.py not given (RECORDS_LINE)")
    out, finalize = run
    spec = importlib.util.spec_from_file_location("records_line_ref", RECORDS_LINE)
    records_line = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(records_line)
    report, evs, files, read_json = records_line.load_output(str(out))
    converted, entries = records_line.apply_records(report, evs, files, read_json)
    finalize()
    assert (out / "Result.md").read_text(encoding="utf-8") == converted
    assert [e["line"] for e in entries if e["line"]] == [LINE_F1, LINE_F4]
    report2, evs2, files2, read_json2 = records_line.load_output(str(out))
    assert records_line.apply_records(report2, evs2, files2, read_json2)[0] == report2  # idempotent on the kit's report


# the protocol text --------------------------------------------------------------------------------------------------


def test_final_protocol_is_the_protocol_plus_one_sentence():
    old, new = PROTOCOL_BASE.read_text(encoding="utf-8"), PROTOCOL_FINAL.read_text(encoding="utf-8")
    added = (' `ev.finalize()` also writes a "Records (evkit)" line at the end of each finding section, citing that '
             "finding's records and code by path; do not edit or remove that line by hand.")
    assert new.count(added) == 1 and new.replace(added, "") == old
    i = new.index(added)
    assert new[:i].endswith("run it again after any later revision of `Result.md`.")
    assert new[:i].rsplit("\n", 1)[1].startswith("10. **Finish.**")
    assert len(re.findall(r"```python\n(.*?)```", new, re.S)) == 2  # the worked example is unchanged

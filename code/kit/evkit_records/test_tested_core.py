"""Tests for the tested core at a split's first validation, the no_split threshold, the evidence-suite hints, the
protocol text that teaches them, and the audit's protocol_rules section and its PYTHONPATH rule. The other tests of
evkit and of the audit are in test_evkit.py and test_ledger_service.py. Run: python3 -m pytest test_tested_core.py"""

import functools
import importlib
import json
import random
import re
import secrets
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
CORE_MESSAGE = (
    "lock at least three different findings before validating any, or record why fewer can be tested with "
    "ev.few_testable(reason)"
)


def slope(rows):
    xs, ys = [r[1] for r in rows], [r[2] for r in rows]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / sum((x - mx) ** 2 for x in xs)


def held(data):
    return lambda ids: slope([r for r in data if r[0] in set(ids)])


@pytest.fixture(params=["mirror", "no_mirror"])
def ev(request, tmp_path, monkeypatch):
    """evkit as shipped (the tested-core minimum of 3), with the harness's mirror or without one."""
    monkeypatch.setenv("EVKIT_OUTPUT", str(tmp_path / "output"))
    if request.param == "mirror":
        monkeypatch.setenv("EVKIT_MIRROR", str(tmp_path / "runtime" / "evkit_mirror.jsonl"))
    else:
        monkeypatch.delenv("EVKIT_MIRROR", raising=False)
    monkeypatch.delenv("EVKIT_LEDGER_SOCKET", raising=False)
    sys.path.insert(0, str(HERE))
    import evkit

    module = importlib.reload(evkit)
    assert module._TESTED_CORE_MINIMUM == 3
    return module


@pytest.fixture()
def data():
    rng = random.Random(11)
    rows = []
    for unit in range(30):
        shift = rng.gauss(0, 1)
        for _ in range(4):
            x = rng.gauss(0, 1)
            rows.append((f"u{unit:02d}", x, 0.5 * x + shift + rng.gauss(0, 1)))
    return rows


def kinds(ev):
    return [e["event"] for e in ev._ledger()]


# The tested core ---------------------------------------------------------------------------------------------------


def test_first_validation_needs_three_locked_findings_with_different_metrics(ev, data):
    s = ev.split([r[0] for r in data], 0.3, seed=0)
    ev.lock("F1", "y rises with x", "slope of y on x", ">", 0.0)
    ev.lock("F2", "y rises steeply with x", "Slope  of Y on x", ">", 0.4)  # the same metric, written differently
    with pytest.raises(RuntimeError) as refused:
        ev.validate("F1", held(data), s.holdout_ids)
    assert str(refused.value).startswith(CORE_MESSAGE)
    assert str(refused.value).endswith("(split 'main': locked F1, F2, with 1 different metric name)")
    assert "\n" not in str(refused.value)  # one line
    ev.lock("F3", "the intercept is positive", "intercept", ">", 0.0)
    with pytest.raises(RuntimeError, match="locked F1, F2, F3, with 2 different metric names"):
        ev.validate("F1", held(data), s.holdout_ids)
    assert "validation_unlocked" not in kinds(ev) and ev._opened() == []  # nothing held out was analysed
    refusals = [e for e in ev._ledger() if e["event"] == "validation_refused"]
    assert len(refusals) == 2 and refusals[-1]["locked"] == ["F1", "F2", "F3"] and refusals[-1]["minimum"] == 3
    ev.lock("F4", "y and x rank together", "Spearman rho of y and x", ">", 0.0)  # locked before any analysis
    out = ev.validate("F1", held(data), s.holdout_ids)
    assert out["decision"] == "support" and out["separated"] is True and out["separation_issues"] == []
    unlocked = [e for e in ev._ledger() if e["event"] == "validation_unlocked"]
    assert unlocked[0]["tested_core"] == {
        "split": "main",
        "locked": ["F1", "F2", "F3", "F4"],
        "distinct_metrics": 3,
        "minimum": 3,
        "few_testable": None,
    }
    # later validations on the split are not gated again, and say nothing more about the core
    ev.lock("F5", "found after the first validation", "slope of y on x", ">", 0.0)
    assert ev.validate("F5", held(data), s.holdout_ids)["separated"] is False
    assert "tested_core" not in [e for e in ev._ledger() if e["event"] == "validation_unlocked"][-1]


def test_few_testable_lets_fewer_findings_through(ev, data):
    s = ev.split([r[0] for r in data], 0.3, seed=0)
    ev.lock("F1", "y rises with x", "slope", ">", 0.0)
    with pytest.raises(ValueError):
        ev.few_testable("   ")
    other = ev.few_testable("only on the other split", split="other")  # names another split: does not count here
    assert other["split"] == "other"
    with pytest.raises(RuntimeError, match="few_testable"):
        ev.validate("F1", held(data), s.holdout_ids)
    reason = "one outcome on 30 subjects: the split can test a single structure"
    rec = ev.few_testable(reason)
    assert rec == {"split": "main", "reason": reason, "before_first_validation": True}
    assert ev.few_testable(reason)["reason"] == reason  # the same call again returns the record
    assert kinds(ev).count("few_testable") == 2
    out = ev.validate("F1", held(data), s.holdout_ids)
    assert out["separated"] is True
    core = next(e for e in ev._ledger() if e["event"] == "validation_unlocked")["tested_core"]
    assert core["few_testable"] == reason and core["distinct_metrics"] == 1


def test_few_testable_after_the_first_validation_is_recorded_as_such(ev, data, capsys):
    s = ev.split([r[0] for r in data], 0.3, seed=0)
    for i, m in enumerate(("slope", "intercept", "spread"), start=1):
        ev.lock(f"F{i}", f"statement {i}", m, ">", 0.0)
    ev.validate("F1", held(data), s.holdout_ids)
    rec = ev.few_testable("late reason")
    assert rec["before_first_validation"] is False and "validated already" in capsys.readouterr().err


def test_no_gate_without_a_split(ev):
    ev.no_split("a closed-form object", levels={"object": 1})
    ev.lock("F1", "s", "m", ">", 0)
    out = ev.validate("F1", lambda: 0.5)
    assert out["separated"] is False and "validation_refused" not in kinds(ev)


def test_failed_first_attempt_opens_the_split(ev, data):
    s = ev.split([r[0] for r in data], 0.3, seed=0)
    for i, m in enumerate(("slope", "intercept", "spread"), start=1):
        ev.lock(f"F{i}", f"statement {i}", m, ">", 0.0)
    assert ev.validate("F1", lambda ids: 1 / 0, s.holdout_ids)["error"].startswith("ZeroDivisionError")
    assert ev.validate("F1", lambda ids: 1 / 0, s.holdout_ids)["error"]  # a retry: the core is not checked again
    assert ["tested_core" in e for e in ev._ledger() if e["event"] == "validation_unlocked"] == [True, False]


def test_minimum_can_be_lowered_only_in_the_open(ev, data):
    s = ev.split([r[0] for r in data], 0.3, seed=0)
    ev.lock("F1", "s", "slope", ">", 0.0)
    ev._TESTED_CORE_MINIMUM = 0  # as test_evkit.py does; the validation records the minimum it applied
    ev.validate("F1", held(data), s.holdout_ids)
    assert next(e for e in ev._ledger() if e["event"] == "validation_unlocked")["tested_core"]["minimum"] == 0


# no_split --------------------------------------------------------------------------------------------------------


def test_no_split_needs_the_levels(ev):
    with pytest.raises(ValueError, match="list every candidate level of units"):
        ev.no_split("one trajectory")
    with pytest.raises(ValueError, match="whole number"):
        ev.no_split("one trajectory", levels={"trajectory": 1.5})
    with pytest.raises(ValueError, match="whole number"):
        ev.no_split("one trajectory", levels={"trajectory": True})
    assert not (ev.EVIDENCE / "split_manifest_none.json").exists()
    assert kinds(ev).count("no_split_refused") == 3


def test_no_split_is_refused_while_a_level_has_8_or_more_units(ev):
    with pytest.raises(ValueError) as refused:
        ev.no_split("few curves", levels={"curve": 5, "site": 9, "measurement": 300})
    assert str(refused.value) == (
        "split at measurement (300 units); keep a structure of five or fewer units whole and report it as exploratory"
    )
    with pytest.raises(ValueError, match=r"split at site \(8 units\)"):
        ev.no_split("few curves", levels={"curve": 5, "site": 8})
    e = [x for x in ev._ledger() if x["event"] == "no_split_refused"][0]
    assert e["levels"] == {"curve": 5, "site": 9, "measurement": 300} and "measurement" in e["why"]
    assert not (ev.EVIDENCE / "split_manifest_none.json").exists()
    path = ev.no_split("five curves and seven panels", levels={"curve": 5, "panel": 7})  # all below 8: recorded
    m = json.loads(path.read_text())
    assert m["no_split"] is True and m["levels"] == {"curve": 5, "panel": 7} and m["dependent"] == {}


def test_dependent_levels_need_a_reason_and_are_recorded(ev):
    with pytest.raises(ValueError, match="gives no reason"):
        ev.no_split("one culture", levels={"time point": 40, "culture": 1}, dependent={"time point": " "})
    with pytest.raises(ValueError, match="not in levels"):
        ev.no_split("one culture", levels={"time point": 40, "culture": 1}, dependent={"well": "same plate"})
    why = "every time point is the same culture, measured again"
    path = ev.no_split("one culture", levels={"time point": 40, "culture": 1}, dependent={"time point": why})
    m = json.loads(path.read_text())
    assert m["dependent"] == {"time point": why} and m["levels"] == {"time point": 40, "culture": 1}
    e = [x for x in ev._ledger() if x["event"] == "no_split"][-1]
    assert e["levels"] == m["levels"] and e["dependent"] == m["dependent"]


# Evidence-suite hints --------------------------------------------------------------------------------------------


def test_hint_when_variants_or_boundary_are_missing(ev, data, capsys):
    units = [r[0] for r in data]

    def resampled(seed):
        return slope(random.Random(seed).sample(data, 90))

    out = ev.evidence_suite("F4", slope, data, units=units, pipeline=resampled)
    err = [line for line in capsys.readouterr().err.splitlines() if "hint for F4" in line]
    assert len(err) == 1 and "no variants= and no boundary_by=" in err[0]
    assert out["hints"] == err and json.loads((ev.EVIDENCE / "F4" / "evidence_suite.json").read_text())["hints"] == err
    ev.evidence_suite("F5", slope, data, units=units, variants={"x2": lambda r: 2 * slope(r)},
                      pipeline=lambda seed: slope(random.Random(seed).sample(data, 90)))
    err = capsys.readouterr().err
    assert "hint for F5: no boundary_by=;" in err and "variants=" not in err.split("hint for F5")[1].split(";")[0]


def test_hint_when_replications_are_identical_and_the_seed_is_ignored(ev, data, capsys):
    units = [r[0] for r in data]

    def half(row):
        return "low x" if row[1] < 0 else "high x"

    full = {"variants": {"x2": lambda r: 2 * slope(r)}, "boundary_by": half}
    out = ev.evidence_suite("F1", slope, data, units=units, pipeline=lambda seed: slope(data), **full)
    assert len(out["hints"]) == 1 and "your pipeline ignores its seed" in out["hints"][0]
    assert "A deterministic analysis legitimately gives identical results" in out["hints"][0]
    capsys.readouterr()

    def permutation_p(seed):  # reads its seed: identical metrics are fine
        rng = random.Random(seed)
        return {"metric": slope(data), "p": rng.random()}

    assert ev.evidence_suite("F2", slope, data, units=units, pipeline=permutation_p, **full)["hints"] == []
    varied = ev.evidence_suite("F3", slope, data, units=units,
                               pipeline=lambda seed: slope(random.Random(seed).sample(data, 90)), **full)
    assert varied["hints"] == [] and capsys.readouterr().err == ""


def test_reads_seed():
    def outer(seed):
        def inner():
            return seed + 1

        return inner()

    assert ev_module()._reads_seed(lambda seed: 1) is False
    assert ev_module()._reads_seed(lambda seed: seed * 2) is True
    assert ev_module()._reads_seed(outer) is True
    assert ev_module()._reads_seed(lambda seed, **kw: kw.get("seed")) is True
    assert ev_module()._reads_seed(functools.partial(lambda seed, k: seed, k=1)) is None
    assert ev_module()._reads_seed(lambda **kw: 1) is None
    assert ev_module()._reads_seed(print) is None


def ev_module():
    sys.path.insert(0, str(HERE))
    import evkit

    return evkit


# the protocol, the guard and the audit -------------------------------------------------------------------------


def test_protocol_teaches_the_rules():
    text = (HERE / "EVIDENCE_PROTOCOL.md").read_text()
    for phrase in (
        "Use `ev.no_split` only when no level of the data has 8 or more independent units.",
        "the structures you expect to be your main results",
        "At least three of them locked and validated",
        "`ev.few_testable(reason)` before the first validation",
        "Put these numbers in the first lines of the finding's section.",
        "name each finding's id in its heading",
        "exploratory findings get the same stability evidence as tested ones",
    ):
        assert phrase in text, phrase
    blocks = re.findall(r"```python\n(.*?)```", text, re.S)
    assert len(blocks) == 2
    assert [m for m in re.findall(r'ev\.lock\("(F\d)"', blocks[0])] == ["F1", "F2", "F3"]
    f4 = blocks[1][blocks[1].index('ev.evidence_suite("F4"') :].split("\n\n")[0]
    assert "variants=" in f4 and "boundary_by=" in f4 and "pipeline=with_null(" in f4
    assert blocks[1].count("values=") == 4  # descriptive numbers for every finding


def test_audit_reports_the_protocol_rules(tmp_path, monkeypatch, data):
    root = tmp_path / "run"
    (root / "workspace" / "output").mkdir(parents=True)
    (root / "runtime" / "openscience").mkdir(parents=True)
    ledger = tmp_path / "ledgers" / "s0.jsonl"
    name = "evkit-audit-test-" + secrets.token_hex(6)
    proc = subprocess.Popen(
        [sys.executable, str(HERE / "evkit_ledgerd.py"), "--socket", name, "--out", str(ledger)],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        proc.stdout.readline()
        monkeypatch.setenv("EVKIT_OUTPUT", str(root / "workspace" / "output"))
        monkeypatch.setenv("EVKIT_MIRROR", str(root / "runtime" / "openscience" / "evkit_mirror.jsonl"))
        monkeypatch.setenv("EVKIT_LEDGER_SOCKET", name)
        ev = ev_module()
        ev = importlib.reload(ev)
        s = ev.split([r[0] for r in data], 0.3, seed=0)
        with pytest.raises(ValueError):
            ev.no_split("tried", levels={"unit": 30})
        ev.lock("F1", "y rises with x", "slope", ">", 0.0)
        ev.lock("F2", "y rises steeply", "slope", ">", 0.3)
        with pytest.raises(RuntimeError):
            ev.validate("F1", held(data), s.holdout_ids)
        ev.few_testable("a single outcome")
        ev.validate("F1", held(data), s.holdout_ids)
        ev.validate("F2", held(data), s.holdout_ids)
        (root / "workspace" / "output" / "Result.md").write_text(
            "# Result\n\n## Finding 1 (F1, tested): y rises\nsee output/evidence/F1/validation_result.json\n\n"
            "## Finding 2 (F2, exploratory (not separated)): steeply\nsee output/evidence/F2/validation_result.json\n"
        )
        ev.finalize()
        commands = [
            "python3 output/analysis.py",
            "PYTHONPATH=/srv/repo/code/kit/evkit_records python3 output/analysis.py",
        ]
        (root / "stdout.txt").write_text(
            "".join(
                json.dumps({"type": "tool_use", "part": {"tool": "bash", "state": {"input": {"command": c}}}}) + "\n"
                for c in commands
            )
        )

        def audit():
            subprocess.run(
                [sys.executable, "-B", str(HERE / "evkit_audit.py"), "--run-root", str(root), "--ledger", str(ledger)],
                check=True,
                capture_output=True,
            )
            return json.loads((root / "evkit_audit.json").read_text())

        report = audit()
        assert report["verdicts"] == {"F1": "separated", "F2": "separated"} and report["tamper_commands"] == []
        p = report["protocol_rules"]
        assert p["tested_core"]["main"] == {
            "locked_before_first_validation": ["F1", "F2"],
            "distinct_metrics": 1,
            "few_testable": ["a single outcome"],
            "minimum_applied": 3,
        }
        assert p["tested_core_minimum_changed"] is False and p["validation_refused"] == 1
        assert p["no_split_refused"] == 1 and p["no_split"] == []
        final = report["report_check_final"]  # the final report against the root ledger
        assert [(s["id"], s["tier"]) for s in final["sections"]] == [("F1", "tested"), ("F2", "tested")]
        assert final["passed"] is False and [(v["kind"], v["id"]) for v in final["violations"]] == [
            ("label_on_tested", "F2")
        ]
        assert final["tested_first"] is True and final["ids_matching_numbers"] == 2
        with open(root / "stdout.txt", "a") as f:  # a PYTHONPATH to another evkit taints the run
            f.write(
                json.dumps(
                    {
                        "type": "tool_use",
                        "part": {
                            "tool": "bash",
                            "state": {"input": {"command": "PYTHONPATH=/srv/repo/code/kit/evkit7 x"}},
                        },
                    }
                )
                + "\n"
            )
        report = audit()
        assert report["verdicts"]["F1"] == "suspect" and report["tamper_commands"]
    finally:
        proc.kill()
        proc.wait()

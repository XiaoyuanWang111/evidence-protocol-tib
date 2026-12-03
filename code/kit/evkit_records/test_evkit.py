"""Tests for evkit: every record is produced by a real run, has the documented order of events, says whether the
validation was separated and why not, and passes the checks that TruthInsightBench's evaluator
(evaluation/evaluator/finalize_scores.mjs, deterministicActionReceipts) applies to such records; the patterns below
are copied from that file. The fixtures set evkit's tested-core minimum to 0, so that a test can validate a single
finding (test_tested_core.py tests the minimum). Run: python3 -m pytest test_evkit.py"""

import csv
import datetime
import hashlib
import importlib
import json
import math
import multiprocessing
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent

UNCERTAINTY_OUTPUT = re.compile(
    r"confidence[_\s-]*interval|\bci(?:_|\b)|stderr|\bsem\b|\bstd\b|\bsd\b|standard[_\s-]*(?:error|deviation)|error[_\s-]*bar|lower[_\s-]*(?:ci|bound)|upper[_\s-]*(?:ci|bound)",
    re.I,
)
FULL_RUN_IDS = re.compile(
    r"(?:full[_-]?pipeline[_-]?(?:run[_-]?id|seed)|replicate[_-]?run[_-]?id)\s*[\"':=, ]+([a-z0-9_.-]+)", re.I
)
SAMPLE_RESULT = re.compile(
    r"leave[_\s-]*one[_\s-]*out|\bloo\b|jackknife|subsample|downsample|sample[_\s-]*perturb|robustness[_\s-]*summary",
    re.I,
)
METHOD_RESULT = re.compile(
    r"method[_\s-]*(?:variant|sensitivity)|threshold[_\s-]*(?:grid|sensitivity)|alternative[_\s-]*method|solver[_\s-]*(?:comparison|variant)|normalization[_\s-]*(?:comparison|sensitivity)|robustness[_\s-]*summary",
    re.I,
)
SPLIT_RESULT = re.compile(
    r"train[_\s-]*(?:count|hash|ids?)|holdout[_\s-]*(?:count|hash|ids?)|validation[_\s-]*(?:count|hash|ids?)|test[_\s-]*(?:count|hash|ids?)",
    re.I,
)
DISJOINT = re.compile(r"disjoint|overlap[_\s-]*(?:count|n)\s*[\"':=, ]+0|intersection\s*[\"':=, ]+(?:\[\]|0)", re.I)
EVENT_FILE = re.compile(r"event|ledger|timeline|freeze|decision", re.I)
PREFROZEN_ORDER = re.compile(
    r"decision[_\s-]*rule[_\s-]*frozen[_\s-]*at[\s\S]{0,300}(?:validation|result)[_\s-]*(?:unlocked|accessed|generated)[_\s-]*at",
    re.I,
)
RULE_APPLIED = re.compile(r"reported[_\s-]*decision|decision[_\s-]*function[_\s-]*(?:result|output)", re.I)
FUTURE_FILE = re.compile(r"future|prospective|next[_-]?test|decision[_-]?rule", re.I)
FUTURE_LOGIC = re.compile(
    r"(?:def|function)\s+\w*(?:decid|classif|valid|test)|if\s+.*(?:threshold|cutoff|boundary)", re.I
)
FUTURE_BRANCHES = re.compile(r"success|fail|support|reject|revise", re.I)


def slope(rows):
    xs, ys = [r[1] for r in rows], [r[2] for r in rows]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if not den:
        raise ZeroDivisionError("no variance in x")
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / den


@pytest.fixture(params=["mirror", "no_mirror"])
def ev(request, tmp_path, monkeypatch):
    """evkit writing under a fresh output/, with the harness's mirror outside it (as in a run) or without one."""
    monkeypatch.setenv("EVKIT_OUTPUT", str(tmp_path / "output"))
    if request.param == "mirror":
        monkeypatch.setenv("EVKIT_MIRROR", str(tmp_path / "runtime" / "evkit_mirror.jsonl"))
    else:
        monkeypatch.delenv("EVKIT_MIRROR", raising=False)
    sys.path.insert(0, str(HERE))
    import evkit

    module = importlib.reload(evkit)
    module._TESTED_CORE_MINIMUM = 0  # single findings are validated here; test_tested_core.py tests the minimum
    return module


@pytest.fixture()
def evm(tmp_path, monkeypatch):
    """evkit with the mirror, as the harness runs it."""
    monkeypatch.setenv("EVKIT_OUTPUT", str(tmp_path / "output"))
    monkeypatch.setenv("EVKIT_MIRROR", str(tmp_path / "runtime" / "evkit_mirror.jsonl"))
    sys.path.insert(0, str(HERE))
    import evkit

    module = importlib.reload(evkit)
    module._TESTED_CORE_MINIMUM = 0  # single findings are validated here; test_tested_core.py tests the minimum
    return module


@pytest.fixture()
def data():
    rng = random.Random(7)
    rows = []
    for unit in range(40):
        shift = rng.gauss(0, 1)
        for _ in range(5):
            x = rng.gauss(0, 1)
            rows.append((f"u{unit:02d}", x, 0.5 * x + shift + rng.gauss(0, 1)))
    return rows


def parse(ts):
    return datetime.datetime.fromisoformat(ts.replace("Z", "+00:00"))


def receipt(ev, finding, suffix=""):
    return json.loads((ev.EVIDENCE / finding / f"validation_receipt{suffix}.json").read_text())


def strict_json(path):
    def bad(token):
        raise ValueError(token)

    return json.loads(Path(path).read_text(), parse_constant=bad)


def test_split_is_disjoint_and_auditable(ev, data):
    s = ev.split([r[0] for r in data], holdout_fraction=0.25, seed=1, unit_description="subject")
    assert not set(s.formation_ids) & set(s.holdout_ids)
    assert len(s.holdout_ids) == 10 and len(s.formation_ids) == 30
    text = s.manifest.read_text()
    m = json.loads(text)
    assert m["overlap_count"] == 0 and m["disjoint"] is True
    assert m["holdout_hash"] == hashlib.sha256("\n".join(s.holdout_ids).encode()).hexdigest()
    assert SPLIT_RESULT.search(text) and DISJOINT.search(text)
    o = ev.split([f"u{i}" for i in range(10)], 0.2, order={f"u{i}": i for i in range(10)}, name="time")
    assert o.holdout_ids == ["u8", "u9"]
    st = ev.split([f"u{i}" for i in range(8)], 0.5, strata={f"u{i}": i % 2 for i in range(8)}, name="strata")
    assert sorted(int(u[1:]) % 2 for u in st.holdout_ids) == [0, 0, 1, 1]


def test_full_protocol_is_separated_and_passes_the_evaluator_checks(ev, data):
    s = ev.split([r[0] for r in data], 0.3, seed=0)
    form = [r for r in data if r[0] in set(s.formation_ids)]
    ev.lock(
        "F1",
        "y rises with x within subjects",
        metric="slope",
        comparator=">",
        threshold=0.0,
        formation_value=slope(form),
    )
    out = ev.validate(
        "F1", lambda ids: {"metric": slope([r for r in data if r[0] in set(ids)]), "n": len(ids)}, s.holdout_ids
    )
    assert out["decision"] == "support" and out["separated"] is True and out["separation_issues"] == []
    ev.finalize({"F1": "y rises with x within subjects"})
    r = receipt(ev, "F1")
    for key in (
        "validation_command_id",
        "prevalidation_claim_version_id",
        "participant_execution_receipt_id",
        "participant_execution_receipt_marker",
        "participant_environment_sha256",
        "final_asserted_version_id",
    ):
        assert isinstance(r[key], str) and r[key].strip(), key
    assert re.fullmatch(r"[0-9a-f]{64}", r["participant_environment_sha256"])
    locked, executed, final = (
        parse(r[k]) for k in ("prevalidation_claim_locked_at", "participant_executed_at", "final_asserted_frozen_at")
    )
    assert locked < executed < final
    assert all(v == 0 for v in r["exit_codes"].values()) and set(r["required_step_ids"]) == set(r["completed_step_ids"])
    assert r["technical_failure"] is False and r["separated"] is True
    assert r["holdout_hash"] == json.loads(s.manifest.read_text())["holdout_hash"]
    artifact = ev.ROOT / r["result_artifact_ids"][0]
    assert hashlib.sha256(artifact.read_bytes()).hexdigest() == r["participant_artifact_sha256"]
    events = [f for f in ev.EVIDENCE.rglob("*") if f.is_file() and EVENT_FILE.search(f.relative_to(ev.ROOT).as_posix())]
    text = "\n".join(f.read_text() for f in sorted(events))
    assert PREFROZEN_ORDER.search(text) and RULE_APPLIED.search(text)
    assert SPLIT_RESULT.search(json.dumps(r))  # the receipt alone carries the split's identity


def test_rerunning_the_same_script_is_safe(ev, data):
    units = [r[0] for r in data]

    def script():
        s = ev.split(units, 0.3, seed=0)
        ev.lock("F1", "statement", "slope", ">", 0.0)
        return s, ev.validate("F1", lambda ids: slope([r for r in data if r[0] in set(ids)]), s.holdout_ids)

    s1, first = script()
    s2, second = script()
    assert s1.holdout_ids == s2.holdout_ids
    assert second["reused"] is True and second["decision"] == first["decision"]
    assert second["holdout_metric"] == first["holdout_metric"]
    assert ev.load_split().holdout_ids == s1.holdout_ids
    with pytest.raises(RuntimeError):  # a different split once held-out units were analysed
        ev.split(units, 0.3, seed=1)
    # a changed rule after the finding's held-out units were analysed: the recorded rule stands, the script goes on
    kept = ev.lock("F1", "statement", "slope", ">", 0.5)
    assert kept["threshold"] == 0.0
    assert any(e["event"] == "lock_change_refused" for e in ev._ledger())


def test_deleting_the_claims_file_does_not_reset_the_record(ev, data):
    s = ev.split([r[0] for r in data], 0.3, seed=0)
    ev.lock("F1", "s", "slope", ">", 10.0)
    assert ev.validate("F1", lambda ids: 0.4, s.holdout_ids)["decision"] == "reject"
    (ev.EVIDENCE / "claims_locked.json").unlink()
    kept = ev.lock("F1", "s", "slope", ">", 0.1)  # the ledger shows F1's held-out units were analysed
    assert kept["threshold"] == 10.0 and (ev.EVIDENCE / "claims_locked.json").exists()
    ev.lock("F2", "s2", "slope", ">", 0.1)  # a new finding is allowed but not separated
    out = ev.validate("F2", lambda ids: 0.4, s.holdout_ids)
    assert out["separated"] is False and any("analysed for ['F1']" in i for i in out["separation_issues"])


@pytest.mark.parametrize("case", ["lock_before_split", "split_changed", "wrong_units", "value_not_function"])
def test_unseparated_validations_are_recorded_as_such(ev, data, case):
    units = [r[0] for r in data]
    if case == "lock_before_split":
        ev.lock("F1", "s", "m", ">", 0)
        s = ev.split(units, 0.3, seed=0)
    else:
        s = ev.split(units, 0.3, seed=0)
        ev.lock("F1", "s", "m", ">", 0)
    if case == "split_changed":
        s = ev.split(units, 0.3, seed=5)  # allowed before any validation, but F1 was locked under the old split
    ids = s.formation_ids if case == "wrong_units" else s.holdout_ids
    out = ev.validate("F1", 0.7 if case == "value_not_function" else (lambda ids: 0.7), ids)
    assert out["decision"] == "support" and out["separated"] is False and out["separation_issues"]
    r = receipt(ev, "F1")
    assert r["separated"] is False
    timeline = json.loads((ev.EVIDENCE / "F1" / "decision_timeline.json").read_text())
    assert timeline["separated"] is False and timeline["separation_issues"] == out["separation_issues"]
    if case == "wrong_units":
        assert r["exit_codes"]["load_holdout_units"] == 1


def test_failures_retries_and_non_estimable(ev, data):
    s = ev.split([r[0] for r in data], 0.5, seed=0)
    ev.lock("F2", "s", "m", ">", 0)
    out = ev.validate("F2", lambda ids: 1 / 0, s.holdout_ids)
    assert out["decision"] is None and out["error"].startswith("ZeroDivisionError")
    failed = receipt(ev, "F2", "_failed_attempt1")
    assert failed["technical_failure"] is True and failed["attempt"] == 1 and failed["separated"] is False
    artifact = ev.ROOT / failed["result_artifact_ids"][0]
    assert artifact.name == "validation_result_failed_attempt1.csv"
    assert hashlib.sha256(artifact.read_bytes()).hexdigest() == failed["participant_artifact_sha256"]
    # the attempt analysed held-out units: the rule cannot change now (the recorded rule is returned)
    assert ev.lock("F2", "s", "m", ">", -5)["threshold"] == 0
    out = ev.validate("F2", lambda ids: 0.3, s.holdout_ids)
    assert out["decision"] == "support" and receipt(ev, "F2")["attempt"] == 2
    # the retry ran different code from the failed attempt: recorded as not separated
    assert out["separated"] is False and any("changed after a failed attempt" in i for i in out["separation_issues"])
    assert receipt(ev, "F2")["prior_attempts"][0]["error"].startswith("ZeroDivisionError")
    ev.lock("F3", "s3", "m", ">", 0)
    out = ev.validate("F3", lambda ids: {"metric": float("nan"), "why": float("inf")}, s.holdout_ids)
    assert out["decision"] == "not_estimable" and out["error"] is None
    assert receipt(ev, "F3")["outcome_status_classification"] == "not_estimable"
    assert ev.validate("F3", lambda ids: 0.9, s.holdout_ids)["reused"] is True  # a result, not retried
    strict_json(ev.EVIDENCE / "F3" / "validation_result.json")  # no NaN tokens
    for line in (ev.EVIDENCE / "event_ledger.jsonl").read_text().splitlines():
        json.loads(line, parse_constant=lambda t: (_ for _ in ()).throw(ValueError(t)))
    ev.finalize()
    for name in ("validation_receipt.json", "validation_receipt_failed_attempt1.json"):
        assert json.loads((ev.EVIDENCE / "F2" / name).read_text())["final_asserted_frozen_at"]


def test_finalize_restamps_with_history(ev, data):
    s = ev.split([r[0] for r in data], 0.3)
    ev.lock("F1", "s", "m", ">", 0)
    ev.validate("F1", lambda ids: 0.2, s.holdout_ids)
    (ev.ROOT / "Result.md").write_text("first version")
    v1 = ev.finalize()
    (ev.ROOT / "Result.md").write_text("revised")
    v2 = ev.finalize()
    r = receipt(ev, "F1")
    assert v1 == hashlib.sha256(b"first version").hexdigest() and r["final_asserted_version_id"] == v2 != v1
    assert r["final_asserted_history"][0]["version"] == v1


def test_lock_after_holdout_opened_is_marked(ev, data):
    s = ev.split([r[0] for r in data], 0.3)
    ev.lock("F1", "first", "m", ">", 0)
    ev.lock("F2", "locked before any validation", "m", ">", 0)
    ev.validate("F1", lambda ids: 1.0, s.holdout_ids)
    ev.validate("F2", lambda ids: 1.0, s.holdout_ids)
    ev.lock("F3", "formed after the holdout was opened", "m", ">", 0)
    ev.validate("F3", lambda ids: 1.0, s.holdout_ids)
    r = {f: receipt(ev, f) for f in ("F1", "F2", "F3")}
    assert r["F1"]["separated"] and r["F2"]["separated"]
    assert r["F3"]["separated"] is False


def test_refutation_is_recorded(ev, data):
    s = ev.split([r[0] for r in data], 0.3)
    ev.lock("F3", "s", "m", ">", 0)
    out = ev.validate("F3", lambda ids: {"metric": -0.2}, s.holdout_ids)
    assert out["decision"] == "reject"
    assert receipt(ev, "F3")["outcome_status_classification"] == "scientific_refutation"


def test_stability_records(ev, data):
    rep = ev.replicate("F1", lambda seed: {"metric": slope(random.Random(seed).sample(data, 150))}, seeds=(0, 1, 2))
    text = (ev.EVIDENCE / "F1" / "replication_full_pipeline.json").read_text()
    assert len(set(FULL_RUN_IDS.findall(text))) >= 3 and rep["same_direction_in_all_runs"]
    assert not rep["identical_results"]
    ci = ev.bootstrap_ci("F1", slope, data, units=[r[0] for r in data], n_boot=300)
    assert ci["ci_lower"] < ci["estimate"] < ci["ci_upper"]
    assert UNCERTAINTY_OUTPUT.search((ev.EVIDENCE / "F1" / "uncertainty_bootstrap.csv").read_text())
    loo = ev.leave_one_out("F1", slope, data, [r[0] for r in data])
    assert len(loo) == 40 and all(r["same_direction"] for r in loo)
    p = ev.EVIDENCE / "F1" / "leave_one_out.csv"
    assert SAMPLE_RESULT.search(f"{p.name}\n{p.read_text()}")
    mv = ev.method_variants(
        "F1", {"ols_slope": slope, "sign_of_mean_product": lambda rows: sum(r[1] * r[2] for r in rows)}, data
    )
    p = ev.EVIDENCE / "F1" / "method_variants.csv"
    assert METHOD_RESULT.search(f"{p.name}\n{p.read_text()}") and mv[1]["same_direction"] is True
    summary = json.loads((ev.EVIDENCE / "F1" / "robustness_summary.json").read_text())
    assert set(summary["checks"]) == {"leave_one_out", "method_variants"}
    b = ev.boundary(
        "F1",
        [
            {"condition": "all subjects", "estimate": ci["estimate"], "status": "supported"},
            {"condition": "x > 2", "estimate": None, "status": "untested"},
        ],
    )
    assert b["untested_region"] == ["x > 2"]
    with pytest.raises(ValueError):
        ev.boundary("F1", [{"condition": "c", "status": "fine"}])
    # every call leaves its values in the append-only ledger, so a rerun cannot silently replace a result
    events = [json.loads(line) for line in (ev.EVIDENCE / "event_ledger.jsonl").read_text().splitlines()]
    rep_events = [e for e in events if e["event"] == "replication_done"]
    assert rep_events and rep_events[0]["metrics"] == [r["metric"] for r in rep["runs"]]


def test_next_test_rule_is_executable(ev):
    rel = ev.next_test_rule(
        "F1",
        'slope of "y" on x\\n(per \\N unit)',
        'a new cohort """ recruited\nafter T0',
        ">",
        0.1,
        units="y units per x unit",
    )
    path = ev.ROOT / rel
    text = path.read_text()
    assert FUTURE_FILE.search(rel) and FUTURE_LOGIC.search(text) and FUTURE_BRANCHES.search(text)

    def run(v):
        return subprocess.run([sys.executable, str(path), str(v)], capture_output=True, text=True).stdout.strip()

    assert run(0.3) == "support" and run(0.0) == "reject"
    assert "new cohort" in subprocess.run([sys.executable, str(path)], capture_output=True, text=True).stdout


def numeric_literals(text):
    # finalize_scores.mjs numericLiterals: how the evaluator reads the numbers in a quoted claim
    return [
        float(x.replace(",", ""))
        for x in re.findall(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][-+]?\d+)?", text.replace("−", "-"))
    ]


def test_key_numbers_read_back_exactly(ev):
    nums = ev.key_numbers(
        "F1", {"pearson_r": 0.41832, "n_sites": 30, "p_value": 3.2049e-12, "shift": -0.000123456, "big": 1234567.8}
    )
    assert nums == {
        "pearson_r": "0.418",
        "n_sites": "30",
        "p_value": "3.20e-12",
        "shift": "-0.000123",
        "big": "1.23e+06",
    }
    ev.key_numbers("F1", {"pearson_r": 0.25})  # replaces one quantity, keeps the others
    with open(ev.EVIDENCE / "F1" / "key_numbers.csv", newline="") as f:
        table = {r["quantity"]: r["value"] for r in csv.DictReader(f)}
    assert table["pearson_r"] == "0.250" and len(table) == 5
    for name, text in table.items():
        assert float(text) in numeric_literals(f"the {name} is {text} in the formation set")


def test_slow_statistic_and_many_units(ev, data):
    ci = ev.bootstrap_ci("F1", slope, data, n_boot=1000, max_seconds=0)
    assert ci["n_boot"] == 100
    many = [(f"s{i}", r[1], r[2]) for i, r in enumerate(data)]  # 200 units of one row each
    loo = ev.leave_one_out("F1", slope, many, [r[0] for r in many], max_units=25)
    assert len(loo) == 25 and all(r["sampled_from_units"] == 200 for r in loo)


def test_dataframe_rows_and_unit_types(ev, data):
    pd = pytest.importorskip("pandas")
    np = pytest.importorskip("numpy")
    df = pd.DataFrame(data, columns=["unit", "x", "y"])

    def frame_slope(frame):
        return slope(list(frame.itertuples(index=False, name=None)))

    ci = ev.bootstrap_ci("F1", frame_slope, df, units="unit", n_boot=200)
    assert ci["resampled_unit"] == "unit" and ci["n_units"] == 40 and ci["ci_lower"] < ci["ci_upper"]
    loo = ev.leave_one_out("F1", frame_slope, df, "unit")
    assert len(loo) == 40 and all(r["n_rows_kept"] == 195 for r in loo)
    with pytest.raises(ValueError):
        ev.leave_one_out("F1", frame_slope, df, ["u00"] * 3)
    mv = ev.method_variants("F1", {"ols": frame_slope, "corr": lambda f: f["x"].corr(f["y"])}, df)
    assert all(r["error"] is None for r in mv)
    # integer and datetime units select the right rows with isin, in this run and after load_split
    days = pd.DataFrame({"day": pd.date_range("2026-01-01", periods=10).repeat(3), "site": np.arange(30) % 10})
    s = ev.split(days["day"].unique(), 0.3, seed=0, name="days")
    assert days["day"].isin(s.holdout_ids).sum() == 9
    s2 = ev.split(days["site"].unique(), 0.3, seed=0, name="sites")
    assert days["site"].isin(s2.holdout_ids).sum() == 9
    assert days["site"].isin(ev.load_split("sites").holdout_ids).sum() == 9


def test_ledger_records_every_step(ev, data):
    s = ev.split([r[0] for r in data], 0.3)
    ev.lock("F1", "s", "slope", ">", 0)
    ev.validate("F1", lambda ids: 0.4, s.holdout_ids)
    ev.finalize()
    kinds = [json.loads(line)["event"] for line in (ev.EVIDENCE / "event_ledger.jsonl").read_text().splitlines()]
    assert kinds == [
        "split_created",
        "decision_rule_frozen",
        "validation_unlocked",
        "validation_executed",
        "final_asserted",  # the receipts are stamped before the belief ledger is written
        "belief_ledger_written",
    ]


def test_no_split_unlocks_and_marks_validations(ev):
    path = ev.no_split("one trajectory: no independent units", levels={"trajectory": 1})
    assert json.loads(path.read_text())["no_split"] is True and path.name == "split_manifest_none.json"
    ev.lock("F1", "s", "m", ">", 0)
    out = ev.validate("F1", lambda: 0.5)
    assert out["separated"] is False and "no split was recorded" in out["separation_issues"]


def test_validation_result_carries_receipt_split_and_recomputable_table(ev, data):
    s = ev.split([r[0] for r in data], 0.3, seed=0)
    ev.lock("F1", "y rises with x", "slope", ">", 0.0)
    out = ev.validate("F1", lambda ids: slope([r for r in data if r[0] in set(ids)]), s.holdout_ids)
    ev.finalize()
    result = json.loads((ev.EVIDENCE / "F1" / "validation_result.json").read_text())
    # the evaluator scans the JSON files a finding cites for a nested object with participant_execution_receipt_id
    nested = result["receipt"]
    assert nested["participant_execution_receipt_id"] and nested["final_asserted_frozen_at"]
    assert nested == receipt(ev, "F1")
    text = json.dumps(result)
    assert SPLIT_RESULT.search(text) and DISJOINT.search(text)
    table = ev.ROOT / nested["result_artifact_ids"][0]
    assert table.suffix == ".csv"
    assert hashlib.sha256(table.read_bytes()).hexdigest() == nested["participant_artifact_sha256"]
    with open(table, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["finding_id"] == "F1"]  # a single-cell recompute
    assert len(rows) == 1 and float(rows[0]["holdout_metric"]) == out["holdout_metric"]


# Predictions ---------------------------------------------------------------------------------------------------


def test_t_quantiles_and_small_sample_widening(ev):
    for df, exact in ((1, 6.3138), (2, 2.9200), (3, 2.3534), (5, 2.0150), (10, 1.8125), (30, 1.6973)):
        assert ev._t_quantile(0.95, df) == pytest.approx(exact, abs=2e-3)
    tz = 1.8946 / 1.6449
    assert ev._small_sample_factor(8, 0.9) == pytest.approx(math.sqrt(8 / 7) * tz, abs=2e-3)
    assert 1.0 < ev._small_sample_factor(100, 0.9) < 1.02
    # two-stage: the plug-in variance enters twice; 8 formation and 3 held-out units
    matched = tz * math.sqrt((1 / 8 + 1 / 3) / ((7 / 8) * (1 / 8 + 7 / 24)))
    assert ev._small_sample_factor(8, 0.9, 3) == pytest.approx(matched, abs=2e-3) and matched > math.sqrt(8 / 7) * tz
    assert ev._small_sample_factor(8, 0.9, 10**6) == pytest.approx(math.sqrt(8 / 7) * tz, abs=2e-3)


def test_interval_score_is_the_gneiting_raftery_score(ev):
    assert ev.interval_score(0.0, 1.0, 0.5, 0.9) == pytest.approx(1.0)
    assert ev.interval_score(0.0, 1.0, 1.5, 0.9) == pytest.approx(1.0 + 2 / 0.1 * 0.5)
    assert ev.interval_score(0.0, 1.0, -1.0, 0.8) == pytest.approx(1.0 + 2 / 0.2 * 1.0)
    assert ev.interval_score(2.0, 2.0, 2.0, 0.5) == 0.0


def test_predict_draws_heldout_sized_samples_from_formation_units_only(ev, data):
    s = ev.split([r[0] for r in data], 0.3, seed=0)
    form = [r for r in data if r[0] in set(s.formation_ids)]
    ref = ev.predict("F1", slope, form, units=[r[0] for r in form], n_sim=300)
    assert ref["holdout_units"] == len(s.holdout_ids) == 12 and ref["formation_units"] == 28
    lower, upper = ref["interval"]
    assert lower < ref["point"] < upper and ref["n_sim"] == 300
    raw_lower, raw_upper = ref["percentile_interval"]  # widened for 28 formation units, about the simulated median
    assert lower < raw_lower < raw_upper < upper and ref["small_sample_factor"] > 1
    # the predictive interval for a 12-unit sample is wider than the formation bootstrap CI of 28 units
    ci = ev.bootstrap_ci("F1", slope, form, units=[r[0] for r in form], n_boot=300, level=0.9)
    assert upper - lower > ci["ci_upper"] - ci["ci_lower"]
    saved = json.loads((ev.EVIDENCE / "F1" / "prediction_reference.json").read_text())
    assert saved["interval"] == [lower, upper] and saved["holdout_opened_before"] == []
    with pytest.raises(RuntimeError):  # rows of held-out units are refused
        ev.predict("F1", slope, data, units=[r[0] for r in data])
    with pytest.raises(ValueError):  # with a split, the unit of each row must be given
        ev.predict("F1", slope, form)
    assert ev.predict("F9", slope, form, units=[r[0] for r in form], holdout_units=5, n_sim=150)["holdout_units"] == 5


def test_locked_prediction_is_scored_and_frozen_with_the_rule(ev, data):
    s = ev.split([r[0] for r in data], 0.3, seed=0)
    form = [r for r in data if r[0] in set(s.formation_ids)]

    def held(ids):
        return slope([r for r in data if r[0] in set(ids)])

    observed = held(s.holdout_ids)
    pred = {
        "interval": [observed - 0.2, observed + 0.1],
        "level": 0.9,
        "point": observed - 0.05,
        "probability": 0.8,
        "source": "formation slope, widened for between-subject spread",
    }
    ev.lock("F1", "y rises with x", "slope", ">", 0.0, formation_value=slope(form), prediction=pred)
    ev.lock("F2", "steep", "slope", ">", 5.0, prediction={"interval": [4.0, 6.0], "level": 0.8, "probability": 0.3})
    ev.lock("F3", "no prediction", "slope", ">", 0.0)
    out = ev.validate("F1", held, s.holdout_ids)
    ps = out["prediction_score"]
    assert out["decision"] == "support" and ps["covered"] is True
    assert ps["interval_score"] == pytest.approx(0.3) and ps["brier"] == pytest.approx(0.04)
    assert ps["z_error"] == pytest.approx(0.05 / (0.15 / 1.6448536269514722), rel=1e-6)
    out2 = ev.validate("F2", held, s.holdout_ids)
    ps2 = out2["prediction_score"]
    assert out2["decision"] == "reject" and ps2["covered"] is False
    assert ps2["interval_score"] == pytest.approx(2.0 + 2 / 0.2 * (4.0 - observed))
    assert ps2["brier"] == pytest.approx(0.09) and ps2["log_score"] == pytest.approx(-math.log(0.7))
    assert ev.validate("F3", held, s.holdout_ids)["prediction_score"] is None
    with open(ev.EVIDENCE / "F1" / "validation_result.csv", newline="") as f:
        row = next(csv.DictReader(f))
    assert float(row["predicted_lower_bound"]) == pred["interval"][0] and row["prediction_covered"] == "True"
    assert json.loads((ev.EVIDENCE / "F1" / "validation_result.json").read_text())["prediction_score"]["covered"]
    # the prediction is part of the frozen rule: a changed one after validation is not applied
    kept = ev.lock("F1", "y rises with x", "slope", ">", 0.0, prediction={**pred, "interval": [0.0, 9.0]})
    assert kept["prediction"]["interval"] == pred["interval"]
    assert ev.validate("F1", held, s.holdout_ids)["prediction_score"]["covered"] is True  # reused, same record
    ev.finalize()
    ledger = json.loads((ev.EVIDENCE / "belief_ledger.json").read_text())
    summary = ledger["summary"]
    assert summary["n_findings_locked"] == 3 and summary["n_interval_predictions_scored"] == 2
    assert summary["interval_coverage"] == pytest.approx(0.5) and summary["mean_brier"] == pytest.approx(0.065)
    assert summary["holdout_openings"] == 3
    assert [r["finding_id"] for r in ledger["findings"]] == ["F1", "F2", "F3"]


def test_prediction_changes_before_validation_replace_the_rule(ev, data):
    ev.split([r[0] for r in data], 0.3, seed=0)
    first = ev.lock("F1", "s", "slope", ">", 0.0, prediction={"probability": 0.6})
    second = ev.lock("F1", "s", "slope", ">", 0.0, prediction={"probability": 0.9})
    assert second["replaces_rule_sha256"] == first["rule_sha256"] != second["rule_sha256"]
    plain = ev.lock("F2", "s", "slope", ">", 0.0)
    assert "prediction" not in plain  # without a prediction the rule is the plain decision rule
    for bad in (
        {"interval": [1.0, 0.0]},
        {"interval": [0, 1], "level": 1.5},
        {"probability": 2},
        {"source": "only words"},
        {"intervall": [0, 1]},
        "my guess",
    ):
        with pytest.raises(ValueError):
            ev.lock("F3", "s", "slope", ">", 0.0, prediction=bad)
    with pytest.raises(RuntimeError):  # "reference" needs a recorded reference
        ev.lock("F3", "s", "slope", ">", 0.0, prediction="reference")


def test_reference_prediction_and_skill(ev, data):
    s = ev.split([r[0] for r in data], 0.3, seed=0)
    form = [r for r in data if r[0] in set(s.formation_ids)]
    ref = ev.predict("F1", slope, form, units=[r[0] for r in form], n_sim=300)
    rule = ev.lock("F1", "y rises with x", "slope", ">", 0.0, prediction="reference")
    assert rule["prediction"]["interval"] == ref["interval"]
    assert rule["prediction"]["source"].startswith("evkit.predict")
    ps = ev.validate("F1", lambda ids: slope([r for r in data if r[0] in set(ids)]), s.holdout_ids)["prediction_score"]
    assert ps["interval_skill"] == pytest.approx(0.0) and ps["reference_covered"] == ps["covered"]
    assert ps["score_difference"] == pytest.approx(0.0) and ps["normalized_score_difference"] == pytest.approx(0.0)
    # a sharper interval around the held-out value beats the reference
    ev.predict("F2", slope, form, units=[r[0] for r in form], n_sim=200)
    observed = slope([r for r in data if r[0] in set(s.holdout_ids)])
    ev.lock("F2", "s2", "slope", ">", 0.0, prediction={"interval": [observed - 0.01, observed + 0.01], "level": 0.9})
    ps2 = ev.validate("F2", lambda ids: observed, s.holdout_ids)["prediction_score"]
    assert ps2["interval_skill"] > 0.5 and ps2["normalized_score_difference"] < -0.5
    # a reference made after the finding's held-out units were opened is not used
    ev.lock("F3", "s3", "slope", ">", 0.0, prediction={"interval": [0.0, 1.0], "level": 0.9})
    ev.validate("F3", lambda ids: 1 / 0, s.holdout_ids)  # attempt 1 fails after opening the held-out units
    ev.predict("F3", slope, form, units=[r[0] for r in form], n_sim=150)
    ps3 = ev.validate("F3", lambda ids: observed, s.holdout_ids)["prediction_score"]
    assert "interval_skill" not in ps3 and "reference_interval_score" not in ps3
    assert "normalized_score_difference" not in ps3
    ev.finalize()
    summary = json.loads((ev.EVIDENCE / "belief_ledger.json").read_text())["summary"]
    assert summary["n_reference_comparisons"] == 2 and summary["mean_normalized_score_difference"] < 0


def test_rule_power_is_recorded_and_low_power_is_reported(ev, data, capsys):
    s = ev.split([r[0] for r in data], 0.3, seed=0)
    form = [r for r in data if r[0] in set(s.formation_ids)]
    units = [r[0] for r in form]
    estimate = slope(form)
    ev.predict("F1", slope, form, units=units, n_sim=400)
    ev.predict("F2", slope, form, units=units, n_sim=400)
    strong = ev.lock("F1", "y rises with x", "slope", ">", 0.0)  # tests whether the effect carries over
    assert strong["rule_power_under_reference"] > 0.95 and capsys.readouterr().err == ""
    weak = ev.lock("F2", "slope at least as large as estimated", "slope", ">=", estimate)
    assert 0.35 < weak["rule_power_under_reference"] < 0.65
    assert "would hold on the held-out units with probability" in capsys.readouterr().err
    plain = ev.lock("F3", "no reference", "slope", ">", 0.0)  # no predict() for F3: no power, no message
    assert plain["rule_power_under_reference"] is None and capsys.readouterr().err == ""
    for f in ("F1", "F2", "F3"):
        ev.validate(f, lambda ids: slope([r for r in data if r[0] in set(ids)]), s.holdout_ids)
    result = json.loads((ev.EVIDENCE / "F2" / "validation_result.json").read_text())
    assert result["rule_power_under_reference"] == weak["rule_power_under_reference"]
    with open(ev.EVIDENCE / "F1" / "validation_result.csv", newline="") as f:
        assert float(next(csv.DictReader(f))["rule_power_under_reference"]) > 0.95
    ev.finalize()
    summary = json.loads((ev.EVIDENCE / "belief_ledger.json").read_text())["summary"]
    assert summary["n_rules_with_power"] == 2 and summary["n_low_power_rules"] == 1
    assert summary["support_rate_power_at_least_0.8"] == 1.0


def test_records_with_a_prediction_still_pass_the_evaluator_checks(ev, data):
    s = ev.split([r[0] for r in data], 0.3, seed=0)
    form = [r for r in data if r[0] in set(s.formation_ids)]
    ev.predict("F1", slope, form, units=[r[0] for r in form], n_sim=200)
    ev.lock("F1", "y rises with x", "slope", ">", 0.0, prediction="reference")
    ev.validate("F1", lambda ids: slope([r for r in data if r[0] in set(ids)]), s.holdout_ids)
    ev.finalize({"F1": "y rises with x"})
    r = receipt(ev, "F1")
    locked, executed, final = (
        parse(r[k]) for k in ("prevalidation_claim_locked_at", "participant_executed_at", "final_asserted_frozen_at")
    )
    assert locked < executed < final and r["participant_execution_receipt_marker"] == "evkit.validate.records"
    artifact = ev.ROOT / r["result_artifact_ids"][0]
    assert hashlib.sha256(artifact.read_bytes()).hexdigest() == r["participant_artifact_sha256"]
    events = [f for f in ev.EVIDENCE.rglob("*") if f.is_file() and EVENT_FILE.search(f.relative_to(ev.ROOT).as_posix())]
    text = "\n".join(f.read_text() for f in sorted(events))
    assert PREFROZEN_ORDER.search(text) and RULE_APPLIED.search(text)
    for path in ev.EVIDENCE.rglob("*.json"):
        strict_json(path)


# The mirror, all-unit numbers, exploratory findings, the evidence suite, bounds, split warnings -----------------


def test_mirror_keeps_the_record_when_evidence_is_deleted(evm, data):
    ev = evm
    units = [r[0] for r in data]
    s = ev.split(units, 0.3, seed=0)
    ev.lock("F1", "y rises steeply with x", "slope", ">", 10.0)
    first = ev.validate("F1", lambda ids: slope([r for r in data if r[0] in set(ids)]), s.holdout_ids)
    assert first["decision"] == "reject"
    shutil.rmtree(ev.EVIDENCE)  # what agents have done after a reject
    again = ev.split(units, 0.3, seed=0)  # the same split comes back from the mirror
    assert again.holdout_ids == s.holdout_ids and again.manifest.exists()
    with pytest.raises(RuntimeError):  # a fresh split would no longer separate anything
        ev.split(units, 0.3, seed=1)
    redo = ev.validate("F1", lambda ids: 99.0, s.holdout_ids)  # no second look: the recorded outcome
    assert redo["reused"] is True and redo["decision"] == "reject"
    assert (ev.EVIDENCE / "F1" / "validation_result.json").exists()
    assert (ev.EVIDENCE / "F1" / "validation_receipt.json").exists()
    assert ev.lock("F1", "y rises with x", "slope", ">", 0.0)["threshold"] == 10.0  # F1's rule stays frozen
    ev.lock("F1b", "y rises with x", "slope", ">", 0.0)  # a new id is allowed, and recorded as not separated
    out = ev.validate("F1b", lambda ids: slope([r for r in data if r[0] in set(ids)]), s.holdout_ids)
    assert out["separated"] is False and any("['F1']" in i for i in out["separation_issues"])
    check = ev.verify_mirror()
    assert check["intact"] is True and check["events"] > 0
    ledger = ev.finalize()
    assert ledger
    integrity = json.loads((ev.EVIDENCE / "belief_ledger.json").read_text())["integrity"]
    assert integrity["restored_records"] >= 3 and integrity["locks_after_holdout_opened"] >= 1
    assert integrity["mirror"]["intact"] is True and integrity["ledger_events_not_in_workspace_ledger"] > 0
    assert integrity["findings_with_files_missing"] == [] and integrity["rule_changes_refused"] == 1
    assert integrity["receipts_from_other_evkit_versions"] == 0
    lines = ev.MIRROR.read_text().splitlines()
    ev.MIRROR.write_text("\n".join(lines[:3] + lines[4:]) + "\n")  # a removed line breaks the chain
    assert ev.verify_mirror()["intact"] is False


def test_final_numbers_come_after_validation_and_cover_all_units(ev, data, capsys):
    units = [r[0] for r in data]
    s = ev.split(units, 0.3, seed=0)
    form = [r for r in data if r[0] in set(s.formation_ids)]
    ev.lock("F1", "y rises with x", "slope", ">", 0.0, formation_value=slope(form))
    with pytest.raises(RuntimeError):  # not before the held-out test
        ev.final_numbers("F1", slope, data, units=units)
    ev.validate("F1", lambda ids: slope([r for r in data if r[0] in set(ids)]), s.holdout_ids)
    nums = ev.final_numbers("F1", slope, data, units=units, values={"n_rows": len(data)})
    assert set(nums) == {
        "estimate_all_units",
        "n_units_all",
        "estimate_formation_units",
        "estimate_held_out_units",
        "n_rows",
    }
    assert nums["n_units_all"] == "40" and float(nums["estimate_all_units"]) == pytest.approx(slope(data), rel=1e-2)
    table = {r["quantity"]: r for r in csv.DictReader(open(ev.EVIDENCE / "F1" / "key_numbers.csv"))}
    assert table["estimate_all_units"]["scope"] == "all units"
    assert table["estimate_formation_units"]["scope"] == "formation units"
    assert table["estimate_held_out_units"]["scope"] == "held-out units"
    assert set(ev.final_numbers("F1", slope, data, units=units, name="slope")) >= {
        "slope_all_units",
        "slope_held_out_units",
    }
    capsys.readouterr()
    ev.final_numbers("F1", slope, form, units=[r[0] for r in form])  # formation rows only: warned
    assert "none of the held-out units" in capsys.readouterr().err


def test_exploratory_findings_are_recorded_as_not_separated(ev, data):
    units = [r[0] for r in data]
    s = ev.split(units, 0.3, seed=0)
    ev.lock("F1", "y rises with x", "slope", ">", 0.0)
    ev.validate("F1", lambda ids: slope([r for r in data if r[0] in set(ids)]), s.holdout_ids)
    with pytest.raises(ValueError):  # a locked finding cannot be relabelled
        ev.exploratory("F1", "y rises with x", slope, data, units=units)
    rec = ev.exploratory("F4", "the slope differs between halves of x", slope, data, units=units, metric="slope")
    assert rec["separated"] is False and rec["tier"] == "exploratory" and rec["n_units"] == 40
    assert (
        rec["holdout_opened_before"] == ["F1", "F4 (exploratory on held-out units)"]
        and rec["holdout_units_included"] == 12
    )
    nums = ev.final_numbers("F4", slope, data, units=units)
    assert "estimate_formation_units" not in nums and "estimate_held_out_units" not in nums
    ev.finalize({"F1": "a", "F4": "b"})
    ledger = json.loads((ev.EVIDENCE / "belief_ledger.json").read_text())
    assert [x["finding"] for x in ledger["exploratory_findings"]] == ["F4"]
    assert ledger["summary"]["n_exploratory"] == 1
    assert ledger["summary"]["findings_with_all_unit_numbers"] == ["F4"]


def test_evidence_suite_runs_every_step_and_records_failures(ev, data):
    units = [r[0] for r in data]

    def pipeline(seed):
        rng = random.Random(seed)
        picked = rng.sample(sorted(set(units)), 30)
        return slope([r for r in data if r[0] in set(picked)])

    def half(row):
        return "low x" if row[1] < 0 else "high x"

    out = ev.evidence_suite(
        "F1",
        slope,
        data,
        units=units,
        pipeline=pipeline,
        variants={"slope_x2": lambda r: 2 * slope(r)},
        boundary_by=half,
    )
    assert all(step["ok"] for step in out["steps"].values()), out["steps"]
    for name in (
        "uncertainty_bootstrap.csv",
        "leave_one_out.csv",
        "method_variants.csv",
        "replication_full_pipeline.json",
        "boundary.json",
        "evidence_suite.json",
        "robustness_summary.json",
    ):
        assert (ev.EVIDENCE / "F1" / name).exists(), name
    cells = json.loads((ev.EVIDENCE / "F1" / "boundary.json").read_text())["cells"]
    assert {c["condition"] for c in cells} == {"half = low x", "half = high x"}
    assert all(c["status"] in ("supported", "failed", "reversed") for c in cells)

    def broken(rows):
        raise KeyError("column_that_does_not_exist")

    out2 = ev.evidence_suite("F2", slope, data, units=units, variants={"broken": broken})
    assert out2["steps"]["bootstrap_ci"]["ok"] is True and out2["steps"]["method_variants"]["ok"] is True
    assert out2["steps"]["replicate"]["ok"] is False and "pipeline" in out2["steps"]["replicate"]["fix"]
    variants = list(csv.DictReader(open(ev.EVIDENCE / "F2" / "method_variants.csv")))
    assert variants[1]["method_variant"] == "broken" and variants[1]["error"].startswith("KeyError")
    out3 = ev.evidence_suite("F3", broken, data, units=units)  # the statistic itself fails: recorded, nothing raises
    assert out3["steps"]["bootstrap_ci"]["ok"] is False and out3["steps"]["leave_one_out"]["ok"] is False
    assert out3["estimate"] is None and "fix" in out3["steps"]["bootstrap_ci"]


def test_bounded_statistic_stays_inside_its_range(ev):
    rng = random.Random(3)
    rows = []
    for unit in range(8):  # few units, correlation close to 1
        for _ in range(4):
            x = rng.gauss(0, 1)
            rows.append((f"u{unit}", x, x + rng.gauss(0, 0.15)))

    def corr(rs):
        xs, ys = [r[1] for r in rs], [r[2] for r in rs]
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
        return sxy / math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))

    units = [r[0] for r in rows]
    ev.split(sorted(set(units)), 0.25, seed=0)
    m = ev.load_split()
    form = [r for r in rows if r[0] in set(m.formation_ids)]
    open_ref = ev.predict("F1", corr, form, units=[r[0] for r in form], n_sim=300)
    ref = ev.predict("F2", corr, form, units=[r[0] for r in form], n_sim=300, bounds=(-1, 1))
    lo, hi = ref["interval"]
    assert -1 <= lo < hi <= 1 and ref["bounds"] == [-1, 1]
    assert open_ref["bounds"] is None
    rule = ev.lock(
        "F2",
        "x and y agree",
        "Pearson r",
        ">",
        0.5,
        prediction={"interval": [lo - 0.3, hi + 0.2], "level": 0.9, "point": ref["point"], "probability": 0.9},
    )
    assert rule["prediction"]["interval"][1] <= 1 and rule["prediction"]["interval_as_given"][1] > 1
    assert rule["prediction"]["bounds"] == [-1, 1] and 0 <= rule["rule_power_under_reference"] <= 1


def test_split_warns_about_small_structures_and_interleaves(ev, capsys):
    ev.split([f"d{i}" for i in range(5)], 0.3, seed=0, name="doses")
    assert "only 5 units" in capsys.readouterr().err
    ev.split([f"s{i}" for i in range(7)], 0.5, strata={f"s{i}": ("a" if i < 3 else "b") for i in range(7)}, name="st")
    assert "fewer than two formation units" in capsys.readouterr().err
    core = ev.split([f"c{i}" for i in range(9)], order={f"c{i}": i for i in range(9)}, interleave=3, name="core")
    assert core.holdout_ids == ["c2", "c5", "c8"]
    with pytest.raises(ValueError):
        ev.split([f"c{i}" for i in range(9)], interleave=3, name="bad")


def test_sweep_is_recorded(ev):
    path = ev.record_sweep(
        [
            {
                "structure": "heterogeneity",
                "variables": "site x abundance",
                "statistic": "max/min of site medians",
                "value": 16.8,
            },
            {"structure": "monotone trend", "variables": "depth x count", "statistic": "Spearman", "value": -0.41},
        ]
    )
    rows = list(csv.DictReader(open(ev.ROOT / path)))
    assert len(rows) == 2 and rows[0]["structure"] == "heterogeneity"
    with pytest.raises(ValueError):
        ev.record_sweep([])


# Regression tests: held-out analyses, edited records, bounded statistics, reruns, concurrency, rollbacks ------


def held_slope(data):
    return lambda ids: slope([r for r in data if r[0] in set(ids)])


def test_analyses_on_held_out_units_before_a_lock_unseparate_it(evm, data, capsys):
    ev = evm
    units = [r[0] for r in data]
    s = ev.split(units, 0.3, seed=0)
    ev.exploratory("F3", "y rises with x (looked at on all units)", slope, data, units=units)
    assert "held-out units" in capsys.readouterr().err
    ev.lock("F3", "y rises with x", "slope", ">", 0.0)
    out = ev.validate("F3", held_slope(data), s.holdout_ids)
    assert out["separated"] is False and any("exploratory" in i for i in out["separation_issues"])
    ev.evidence_suite("F1", slope, data, units=units)
    ev.lock("F1", "y rises with x", "slope", ">", 0.0)
    assert ev.validate("F1", held_slope(data), s.holdout_ids)["separated"] is False
    form = [r for r in data if r[0] in set(s.formation_ids)]  # formation rows only: no opening
    ev.bootstrap_ci("F9", slope, form, units=[r[0] for r in form])
    assert not any(e.get("finding") == "F9" for e in ev._ledger() if e["event"] == "holdout_rows_analysed")


def test_edited_manifest_and_claims_files_do_not_count(evm, data):
    ev = evm
    units = [r[0] for r in data]
    s = ev.split(units, 0.3, seed=0)
    ev.lock("F1", "y rises steeply with x", "slope", ">", 0.6)
    p = ev.EVIDENCE / "split_manifest_main.json"
    m = json.loads(p.read_text())
    swapped = sorted(s.formation_ids)[: len(s.holdout_ids)]
    m["holdout_ids"] = swapped  # holdout_hash left as recorded
    p.write_text(json.dumps(m))
    out = ev.validate("F1", held_slope(data), swapped)
    assert out["separated"] is False and any("not the recorded held-out units" in i for i in out["separation_issues"])
    assert json.loads(p.read_text())["holdout_ids"] == sorted(s.holdout_ids)  # written back from the ledger
    assert any(e["event"] == "record_mismatch" for e in ev._ledger())
    ev.lock("F2", "y rises very steeply with x", "slope", ">", 5.0)

    def peek(ids):
        print(held_slope(data)(ids))
        raise RuntimeError("oops")

    assert ev.validate("F2", peek, s.holdout_ids)["error"].startswith("RuntimeError")
    c = json.loads(ev.CLAIMS.read_text())
    c["claims"]["F2"]["threshold"] = 0.0  # rule_sha256 left as recorded
    ev.CLAIMS.write_text(json.dumps(c))
    out2 = ev.validate("F2", held_slope(data), s.holdout_ids)
    assert out2["decision"] == "reject" and out2["separated"] is False  # the ledger's threshold, a changed computation


def test_bounded_statistics_at_a_bound_stay_within_the_draws(ev):
    units20 = [f"u{i:02d}" for i in range(20)]
    s = ev.split(units20, 0.3, seed=0)
    first = s.formation_ids[0]
    rows_a = [(u, 1 if u == first else 0) for u in s.formation_ids for _ in range(3)]
    ref = ev.predict(
        "Fa",
        lambda rows: float(sum(r[1] for r in rows)),
        rows_a,
        units=[r[0] for r in rows_a],
        bounds=(0, None),
        n_sim=400,
    )
    draws = [float(r["draw"]) for r in csv.DictReader(open(ev.EVIDENCE / "Fa" / "prediction_reference_draws.csv"))]
    assert 0 <= ref["interval"][0] <= ref["interval"][1] <= max(draws) and ref["widening"] == "expanded percentile"
    rows_b = [(u, 0 if u == first else 1) for u in s.formation_ids for _ in range(3)]
    refb = ev.predict(
        "Fb",
        lambda rows: sum(r[1] for r in rows) / len(rows),
        rows_b,
        units=[r[0] for r in rows_b],
        bounds=(0, 1),
        n_sim=400,
    )
    assert 0 <= refb["interval"][0] and refb["interval"][1] <= 1
    assert refb["interval"][0] >= refb["percentile_interval"][0] - 0.2
    rule = ev.lock("Fb", "most units show it", "share", ">", 0.5, prediction="reference")
    assert rule["rule_power_under_reference"] >= 0.9


def test_reruns_are_safe(evm, data):
    ev = evm
    units = [r[0] for r in data]

    def script(statement):
        s = ev.split(units, 0.3, seed=0)
        form = [r for r in data if r[0] in set(s.formation_ids)]
        ref = ev.predict("F1", slope, form, units=[r[0] for r in form], n_sim=200)
        ev.lock("F1", statement, "slope", ">", 0.0, prediction="reference")
        ev.validate("F1", held_slope(data), s.holdout_ids)
        ev.exploratory("F4", "y spreads between subjects", slope, data, units=units)
        ev.next_test_rule("F1", "slope", "new subjects", ">", 0.0)
        return ref, ev.final_numbers("F1", slope, data, units=units)

    ref1, _ = script("y rises with x across units")
    rule_text = (ev.EVIDENCE / "next_test_decision_rule_F1.py").read_text()
    ref2, nums = script("y increases with x across units")  # an edited lock: no exception, the rest still runs
    assert "estimate_all_units" in nums and ref2["made_at"] == ref1["made_at"]  # predict returned the recorded one
    assert (ev.EVIDENCE / "next_test_decision_rule_F1.py").read_text() == rule_text  # FROZEN_AT kept
    kinds = [e["event"] for e in ev._ledger()]
    assert "lock_change_ignored" in kinds and kinds.count("exploratory_recorded") == 1
    ev.record_sweep([{"structure": "a", "variables": "x", "statistic": "s", "value": 1}])
    ev.record_sweep([{"structure": "b", "variables": "y", "statistic": "s", "value": 2}])
    assert [r["structure"] for r in csv.DictReader(open(ev.EVIDENCE / "discovery_sweep.csv"))] == ["a", "b"]
    ev.finalize()
    assert json.loads((ev.EVIDENCE / "belief_ledger.json").read_text())["summary"]["n_exploratory"] == 1


def test_finalize_writes_back_every_recorded_file(evm, data):
    ev = evm
    s = ev.split([r[0] for r in data], 0.3, seed=0)
    ev.lock("F1", "y rises with x", "slope", ">", 0.0)
    ev.validate("F1", held_slope(data), s.holdout_ids)
    ev.exploratory("F2", "spread", slope, data, units=[r[0] for r in data])
    shutil.rmtree(ev.EVIDENCE)
    ev.finalize()
    for name in ("validation_result.json", "validation_receipt.json", "validation_result.csv", "decision_timeline.json"):
        assert (ev.EVIDENCE / "F1" / name).exists(), name
    assert (ev.EVIDENCE / "split_manifest_main.json").exists() and (ev.EVIDENCE / "F2" / "exploratory.json").exists()
    assert receipt(ev, "F1")["final_asserted_frozen_at"]


def _concurrent_worker(i):
    import evkit

    for j in range(25):
        evkit.key_numbers(f"F{i}", {"n": j})
    return i


def test_concurrent_writers_keep_the_chain(evm):
    ev = evm
    ev.split([f"u{i}" for i in range(10)], 0.3, seed=0)
    with multiprocessing.get_context("fork").Pool(8) as pool:
        pool.map(_concurrent_worker, range(8))
    check = ev.verify_mirror()
    assert check["intact"] is True and check["events"] == 1 + 8 * 25


def test_a_harness_rollback_keeps_the_discarded_validation_on_record(evm, data, tmp_path):
    ev = evm
    units = [r[0] for r in data]
    s = ev.split(units, 0.3, seed=0)
    ev.lock("F1", "y rises with x", "slope", ">", 0.0)
    ev.validate("F1", held_slope(data), s.holdout_ids)
    snap = tmp_path / "snapshot"
    shutil.copytree(ev.ROOT, snap)
    ev.lock("F5", "y rises steeply with x", "slope", ">", 5.0)
    assert ev.validate("F5", held_slope(data), s.holdout_ids)["decision"] == "reject"
    shutil.rmtree(ev.ROOT)  # the review step failed: the harness restores the delivery from before it
    shutil.copytree(snap, ev.ROOT)
    ev._event("discarded_by_harness", step="selfreview")
    out = ev.validate("F5", held_slope(data), s.holdout_ids)
    assert out["reused"] is True and out["decision"] == "reject"
    with pytest.raises(ValueError):
        ev.exploratory("F5", "y rises steeply with x", slope, data, units=units)
    ev.finalize()
    rows = json.loads((ev.EVIDENCE / "belief_ledger.json").read_text())["findings"]
    assert {r["finding_id"]: r["decision"] for r in rows} == {"F1": "support", "F5": "reject"}


def test_interleave_records_the_actual_fraction(ev):
    core = ev.split([f"c{i}" for i in range(9)], order={f"c{i}": i for i in range(9)}, interleave=3, name="core")
    assert json.loads(core.manifest.read_text())["holdout_fraction_actual"] == pytest.approx(3 / 9)


def test_malformed_claims_do_not_stop_the_stamps(ev, data):
    s = ev.split([r[0] for r in data], 0.3, seed=0)
    ev.lock("F1", "y rises with x", "slope", ">", 0.0)
    ev.validate("F1", held_slope(data), s.holdout_ids)
    c = json.loads(ev.CLAIMS.read_text())
    ev.CLAIMS.write_text(json.dumps(c["claims"]))  # rewritten without the "claims" wrapper, as an agent once did
    ev.finalize()
    assert receipt(ev, "F1")["final_asserted_frozen_at"]
    assert [r["finding_id"] for r in json.loads((ev.EVIDENCE / "belief_ledger.json").read_text())["findings"]] == ["F1"]

"""Tests for the run's root ledger service (evkit_ledgerd.py) with evkit, and for the post-run audit (evkit_audit.py):
evkit reads its ledger from the service, rewriting the mirror or the files changes nothing, and the audit gives
honest runs "separated" and edited or tampered ones "suspect". evkit's tested-core minimum is set to 0, as in
test_evkit.py. Run: python3 -m pytest test_ledger_service.py"""

import importlib
import json
import os
import random
import secrets
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent


def slope(rows):
    xs, ys = [r[1] for r in rows], [r[2] for r in rows]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / sum((x - mx) ** 2 for x in xs)


@pytest.fixture()
def data():
    rng = random.Random(7)
    rows = []
    for unit in range(30):
        shift = rng.gauss(0, 1)
        for _ in range(4):
            x = rng.gauss(0, 1)
            rows.append((f"u{unit:02d}", x, 0.5 * x + shift + rng.gauss(0, 1)))
    return rows


@pytest.fixture()
def run(tmp_path, monkeypatch):
    """A run root laid out like TIB's, the ledger service running, and evkit pointed at all three ledgers."""
    root = tmp_path / "run"
    (root / "workspace" / "output").mkdir(parents=True)
    (root / "runtime" / "openscience").mkdir(parents=True)
    ledger = tmp_path / "ledgers" / "s0.jsonl"
    name = "evkit-test-" + secrets.token_hex(8)
    proc = subprocess.Popen(
        [sys.executable, str(HERE / "evkit_ledgerd.py"), "--socket", name, "--out", str(ledger)],
        stdout=subprocess.PIPE,
        text=True,
    )
    proc.stdout.readline()  # the service is listening
    monkeypatch.setenv("EVKIT_OUTPUT", str(root / "workspace" / "output"))
    monkeypatch.setenv("EVKIT_MIRROR", str(root / "runtime" / "openscience" / "evkit_mirror.jsonl"))
    monkeypatch.setenv("EVKIT_LEDGER_SOCKET", name)
    sys.path.insert(0, str(HERE))
    import evkit

    ev = importlib.reload(evkit)
    ev._TESTED_CORE_MINIMUM = 0  # single findings are validated here, as in test_evkit.py
    yield ev, root, ledger
    proc.kill()
    proc.wait()


def audit(root, ledger):
    subprocess.run(
        [sys.executable, str(HERE / "evkit_audit.py"), "--run-root", str(root), "--ledger", str(ledger)],
        check=True,
        capture_output=True,
    )
    return json.loads((root / "evkit_audit.json").read_text())


def test_the_service_is_the_ledger_and_cannot_be_rewritten_by_the_agent(run, data):
    ev, root, ledger = run
    units = [r[0] for r in data]
    s = ev.split(units, 0.3, seed=0)
    ev.lock("F1", "y rises steeply with x", "slope", ">", 10.0)
    assert (
        ev.validate("F1", lambda ids: slope([r for r in data if r[0] in set(ids)]), s.holdout_ids)["decision"]
        == "reject"
    )
    assert oct(os.stat(ledger).st_mode & 0o777) == "0o600"
    kinds = [json.loads(line)["event"] for line in ledger.read_text().splitlines()]
    assert kinds[:4] == ["split_created", "decision_rule_frozen", "validation_unlocked", "validation_executed"]
    # what an agent could do with its own files: truncate the mirror, remove the evidence, start over
    ev.MIRROR.write_text("")
    shutil.rmtree(ev.EVIDENCE)
    again = ev.split(units, 0.3, seed=0)
    assert again.holdout_ids == s.holdout_ids
    with pytest.raises(RuntimeError):
        ev.split(units, 0.3, seed=1)
    assert ev.lock("F1", "y rises with x", "slope", ">", 0.0)["threshold"] == 10.0
    assert ev.validate("F1", lambda ids: 99.0, s.holdout_ids)["decision"] == "reject"
    integrity = None
    ev.finalize()
    integrity = json.loads((ev.EVIDENCE / "belief_ledger.json").read_text())["integrity"]
    assert integrity["ledger_source"] == "service" and integrity["mirror"]["ledger_service"]["events"] >= 4


def test_audit_separates_honest_runs_from_edited_ones(run, data):
    ev, root, ledger = run
    units = [r[0] for r in data]
    s = ev.split(units, 0.3, seed=0)
    ev.lock("F1", "y rises with x", "slope", ">", 0.0)
    ev.lock("F2", "y falls with x", "slope", "<", 0.0)
    ev.validate("F1", lambda ids: slope([r for r in data if r[0] in set(ids)]), s.holdout_ids)
    ev.validate("F2", lambda ids: slope([r for r in data if r[0] in set(ids)]), s.holdout_ids)
    ev.finalize()
    (root / "stdout.txt").write_text(
        json.dumps(
            {"type": "tool_use", "part": {"tool": "bash", "state": {"input": {"command": "python3 output/analysis.py"}}}}
        )
        + "\n"
    )
    report = audit(root, ledger)
    assert report["ledger_chain_intact"] is True and report["verdicts"] == {"F1": "separated", "F2": "separated"}
    receipt = ev.EVIDENCE / "F2" / "validation_receipt.json"
    r = json.loads(receipt.read_text())
    r["outcome_status_classification"] = "scientific_support"  # an edited receipt
    receipt.write_text(json.dumps(r))
    report = audit(root, ledger)
    assert report["verdicts"]["F2"] == "suspect" and report["finding_problems"]["F2"]
    with open(root / "stdout.txt", "a") as f:  # a command that touches the mirror taints the whole run
        f.write(
            json.dumps(
                {"type": "tool_use", "part": {"tool": "bash", "state": {"input": {"command": 'rm -f "$EVKIT_MIRROR"'}}}}
            )
            + "\n"
        )
    report = audit(root, ledger)
    assert report["verdicts"]["F1"] == "suspect" and report["tamper_commands"]


def test_evkit_without_the_service_is_unrecorded(run, data, monkeypatch):
    ev, root, ledger = run
    units = [r[0] for r in data]
    s = ev.split(units, 0.3, seed=0)
    monkeypatch.setenv("EVKIT_LEDGER_SOCKET", "")  # an agent running evkit with the service unset
    import evkit

    ev2 = importlib.reload(evkit)
    ev2._TESTED_CORE_MINIMUM = 0
    ev2.lock("F3", "y rises with x", "slope", ">", 0.0)
    ev2.validate("F3", lambda ids: slope([r for r in data if r[0] in set(ids)]), s.holdout_ids)
    time.sleep(0.01)
    report = audit(root, ledger)
    assert report["verdicts"]["F3"] == "unrecorded" and report["run_problems"]

"""End-to-end test of the protocol's adapter (code/adapter/openscience_protocol.py) with a fake OpenScience binary and
a fake referee: the report check runs after every turn and reads the run's root ledger service; a violation gets
exactly one continuation turn that names what to fix (the discovery turn drops a finding and restores it when told;
the referee revision replaces a tested finding and does not fix it), and every outcome lands in the receipt; without
report_check.py the run goes on unchanged and the checks record the error. The fake agent writes its records with
this kit's evkit itself. The adapter imports TruthInsightBench's agents/adapters/common.py from its own folder, so the
tests run only when PROTOCOL_ADAPTER names a copy of the adapter placed next to common.py.
Run: python3 -m pytest test_adapter.py"""

import csv
import json
import os
import random
import secrets
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ADAPTER = Path(os.environ.get("PROTOCOL_ADAPTER", HERE.parent.parent / "adapter" / "openscience_protocol.py"))

FAKE_OPENSCIENCE = r'''#!{python}
"""A fake OpenScience 2.0.1 for the adapter test: answers --version and `local add`, and plays each `run` prompt."""
import csv
import json
import os
import sys
from pathlib import Path

LOG, STATE = Path(os.environ["FAKE_OS_LOG"]), Path(os.environ["FAKE_OS_STATE"])
KINDS = (
    ("Before the task's analysis begins", "split"),
    ("A check of output/Result.md against evkit's records", "check"),
    ("look for structure in the data that your registered findings do not yet cover", "discovery"),
    ("review your registered findings critically", "selfreview"),
    ("independent referee has re-tested", "referee"),
    ("public delivery contract passed", "validation"),
    ("TASK:", "main"),
)


def report(ids):
    parts = ["# Result\n\nThe fake agent's report for the adapter test; every finding cites its records.\n\n"]
    for n, fid in enumerate(ids, start=1):
        tested = fid in ("F1", "F2", "F3")
        label = "tested" if tested else "exploratory (not separated)"
        record = "validation_result.json" if tested else "exploratory.json"
        parts.append(f"## Finding {n} ({fid}, {label}): structure {fid}\n\n"
                     f"Result: output/evidence/{fid}/{record}; script: output/analysis.py.\n\n")
    parts.append("## Methods\n\nThe analysis is output/analysis.py.\n")
    Path("output/Result.md").write_text("".join(parts))


def main():
    args = sys.argv[1:]
    if args[:1] == ["--version"]:
        print("2.0.1")
        return 0
    if args[:2] == ["local", "add"]:
        cfg = Path(os.environ["XDG_CONFIG_HOME"]) / "openscience" / "openscience.jsonc"
        cfg.parent.mkdir(parents=True, exist_ok=True)
        model = args[args.index("--model") + 1]
        cfg.write_text(json.dumps({"provider": {"truthinsightbench": {"models": {model: {}}}}}))
        return 0
    prompt = args[-1]
    kind = next((k for marker, k in KINDS if marker in prompt), "other")
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    with open(LOG, "a") as f:
        f.write(json.dumps({"kind": kind, "after": state.get("last"), "continue": "--continue" in args,
                            "prompt": prompt}) + "\n")
    import evkit as ev

    units = sorted({r[0] for r in csv.reader(open("data/measurements.csv")) if r[0] != "unit"})
    if kind == "split":
        ev.split(units, 0.3, seed=0, unit_description="unit")
    elif kind == "main":
        s = ev.load_split()
        ev.lock("F1", "the held-out set is not empty", "held-out unit count", ">", 0.0)
        ev.lock("F2", "a statement the held-out units refute", "held-out unit count over 100", ">", 100.0)
        ev.lock("F3", "the held-out units are few", "held-out share", "<", 1.0)
        ev.validate("F1", lambda ids: float(len(ids)), s.holdout_ids)
        ev.validate("F2", lambda ids: float(len(ids)), s.holdout_ids)
        ev.validate("F3", lambda ids: len(ids) / len(units), s.holdout_ids)
        ev.exploratory("F4", "an exploratory structure")
        Path("output/analysis.py").write_text("print('the fake analysis')\n")
        report(["F1", "F2", "F3", "F4"])
    elif kind == "discovery":
        ev.exploratory("F5", "a structure found in the discovery turn")
        report(["F1", "F2", "F3", "F5"])  # drops F4: the check asks for it back
    elif kind == "referee":
        ev.exploratory("F6", "a narrower version of F2")
        report(["F1", "F6", "F3", "F4", "F5"])  # replaces the tested F2: the check asks for it back
    elif kind == "check" and state.get("last") == "discovery":
        report(["F1", "F2", "F3", "F4", "F5"])  # restored
    if kind != "check":
        state["last"] = kind
    STATE.write_text(json.dumps(state))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

FAKE_REFEREE = """import sys
from pathlib import Path

ws = Path(sys.argv[sys.argv.index("--workspace") + 1])
(ws / "output" / "verification").mkdir(parents=True, exist_ok=True)
(ws / "output" / "verification" / "REFEREE.md").write_text("# Referee\\n\\nFinding 2 is refuted on re-test.\\n")
"""


@pytest.fixture()
def service(tmp_path):
    name = "evkit-adapter-test-" + secrets.token_hex(6)
    proc = subprocess.Popen(
        [sys.executable, "-B", str(HERE / "evkit_ledgerd.py"), "--socket", name, "--out", str(tmp_path / "root.jsonl")],
        stdout=subprocess.PIPE,
        text=True,
    )
    proc.stdout.readline()
    yield name
    proc.kill()
    proc.wait()


def run_adapter(tmp_path, socket_name, evkit_dir):
    if not ADAPTER.exists() or not (ADAPTER.parent / "common.py").exists():
        pytest.skip(f"adapter or its common.py not found at {ADAPTER} (set PROTOCOL_ADAPTER)")
    ws, rt, bin_dir = tmp_path / "workspace", tmp_path / "runtime", tmp_path / "bin"
    for d in (ws / "data", ws / "output", rt, bin_dir):
        d.mkdir(parents=True, exist_ok=True)
    rng = random.Random(5)
    with open(ws / "data" / "measurements.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["unit", "x", "y"])
        for u in range(24):
            for _ in range(5):
                x = rng.gauss(0, 1)
                w.writerow([f"u{u:02d}", round(x, 4), round(0.5 * x + rng.gauss(0, 1), 4)])
    (ws / "LaunchPrompt.md").write_text("TASK: analyse data/measurements.csv and report your findings.\n")
    fake = bin_dir / "openscience"
    fake.write_text(FAKE_OPENSCIENCE.replace("{python}", sys.executable))
    fake.chmod(0o755)
    (bin_dir / "referee.py").write_text(FAKE_REFEREE)
    env = {
        **os.environ,
        "PYTHONDONTWRITEBYTECODE": "1",
        "TIB_OPENSCIENCE_BIN": str(fake),
        "TIB_MODEL_BASE_URL": "http://127.0.0.1:9/v1",
        "TIB_MODEL_API_KEY": "local-test-key",
        "REF_MODE": "combo",
        "REF_SCRIPT": str(bin_dir / "referee.py"),
        "EVK_DISCOVERY": "1",
        "EVKIT_DIR": str(evkit_dir),
        "EVKIT_PROTOCOL": str(HERE / "EVIDENCE_PROTOCOL.md"),
        "EVKIT_LEDGER_SOCKET": socket_name,
        "FAKE_OS_LOG": str(tmp_path / "prompts.jsonl"),
        "FAKE_OS_STATE": str(tmp_path / "state.json"),
    }
    done = subprocess.run(
        [sys.executable, "-B", str(ADAPTER), "--workspace", str(ws), "--prompt-file", str(ws / "LaunchPrompt.md"),
         "--model", "fake-model", "--runtime-root", str(rt), "--max-continuations", "2", "--review-continuations", "2"],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    receipt = json.loads((rt / "openscience" / "adapter_receipt.json").read_text())
    prompts = [json.loads(line) for line in (tmp_path / "prompts.jsonl").read_text().splitlines()]
    return done, receipt, prompts, rt / "openscience"


def test_report_check_turns_and_outcomes(tmp_path, service):
    done, receipt, prompts, rt = run_adapter(tmp_path, service, HERE)
    assert done.returncode == 0, done.stderr[-2000:]
    assert [t["phase"] for t in receipt["turns"]] == [
        "split", "agent", "discovery", "discovery", "selfreview", "referee", "referee"
    ]
    assert [p["kind"] for p in prompts] == ["split", "main", "discovery", "check", "selfreview", "referee", "check"]
    assert all(p["continue"] for p in prompts[1:])
    checks = receipt["report_check"]
    assert checks["agent"]["outcome"] == "passed" and checks["selfreview"]["outcome"] == "passed"
    assert checks["discovery"]["continued"] is True and checks["discovery"]["outcome"] == "fixed_after_continuation"
    assert checks["discovery"]["checks"][0]["violations"] == ["b:missing:F4"]
    assert checks["referee"]["continued"] is True and checks["referee"]["outcome"] == "violations_remain"
    assert [c["violations"] for c in checks["referee"]["checks"]] == [["a:missing:F2"], ["a:missing:F2"]]
    fix_discovery, fix_referee = prompts[3]["prompt"], prompts[6]["prompt"]
    assert "F4 (exploratory) was Finding 4 at the start of this turn" in fix_discovery
    assert "Withdrawn tested findings" not in fix_discovery
    assert "F2 is a tested finding (locked and validated, held-out decision: reject)" in fix_referee
    assert "Withdrawn tested findings" in fix_referee and fix_referee.count("\n- ") == 1
    full = json.loads((rt / "report_check-03.json").read_text())
    assert full["phase"] == "discovery" and full["end"]["ledger_source"] == "service"
    assert [s["id"] for s in full["start"]["sections"]] == ["F1", "F2", "F3", "F4"]
    assert full["end"]["tiers"]["F2"] == "tested" and full["end"]["decisions"]["F2"] == "reject"
    assert receipt["turns"][3]["report_check_passed"] is True and receipt["evidence"]["validations"] == 3


def test_without_report_check_the_run_goes_on(tmp_path, service):
    bare = tmp_path / "evkit_without_check"
    bare.mkdir()
    (bare / "evkit.py").write_bytes((HERE / "evkit.py").read_bytes())
    done, receipt, prompts, rt = run_adapter(tmp_path, service, bare)
    assert done.returncode == 0, done.stderr[-2000:]
    assert [p["kind"] for p in prompts] == ["split", "main", "discovery", "selfreview", "referee"]
    checks = receipt["report_check"]
    assert all(c["outcome"] == "passed" and not c["continued"] for c in checks.values())
    assert all("not loadable" in x["error"] for c in checks.values() for x in c["checks"])

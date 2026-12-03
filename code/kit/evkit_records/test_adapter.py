"""End-to-end test of the final system's adapter (code/adapter/openscience_final.py) with a fake OpenScience binary and
a fake referee, with an agent whose report cites the tested findings' result tables (validation_result.csv; the
delivery contract wants a result) and NOT their validation_result.json by path: (plain) the harness's final finalize
writes records lines that also cite each separated finding's validation result; (finalize) an agent that runs
finalize and later rewrites Result.md without the lines gets the records points, and its own and the final lines
carry the item; (path) with every validation_result.json cited by path, the lines do not repeat it. The adapter
imports TruthInsightBench's agents/adapters/common.py from its own folder, so the tests run only when FINAL_ADAPTER
names a copy of the adapter placed next to common.py. Run: python3 -m pytest test_adapter.py"""

import csv
import hashlib
import json
import os
import random
import secrets
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ADAPTER = Path(os.environ.get("FINAL_ADAPTER", HERE.parent.parent / "adapter" / "openscience_final.py"))

FAKE_OPENSCIENCE = r'''#!{python}
"""A fake OpenScience 2.0.1 for the adapter test: answers --version and `local add`, and plays each `run` prompt. The
split and the main analysis run as scripts under output/; the report cites each tested finding's validation_result.csv
and not its validation_result.json (FAKE_CITE=none), or its validation_result.json (FAKE_CITE=path)."""
import json
import os
import subprocess
import sys
from pathlib import Path

LOG, STATE, MODE = Path(os.environ["FAKE_OS_LOG"]), Path(os.environ["FAKE_OS_STATE"]), os.environ.get("FAKE_MODE", "plain")
CITE = os.environ.get("FAKE_CITE", "none")
KINDS = (
    ("Before the task's analysis begins", "split"),
    ("A check of output/Result.md against evkit's records", "check"),
    ("look for structure in the data that your registered findings do not yet cover", "discovery"),
    ("review your registered findings critically", "selfreview"),
    ("independent referee has re-tested", "referee"),
    ("public delivery contract passed", "validation"),
    ("TASK:", "main"),
)
UNITS = 'import csv\nunits = sorted({r[0] for r in csv.reader(open("data/measurements.csv")) if r[0] != "unit"})\n'
SPLIT = "# output/split_units.py -- writes output/evidence/split_manifest_main.json\nimport evkit as ev\n" + UNITS + \
    'ev.split(units, 0.3, seed=0, unit_description="unit")\n'
MAIN = ("# output/lock_and_validate.py -- writes output/evidence/F1/ to F4/\nimport evkit as ev\n" + UNITS +
        "s = ev.load_split()\n"
        'ev.lock("F1", "the held-out set is not empty", "held-out unit count", ">", 0.0)\n'
        'ev.lock("F2", "a statement the held-out units refute", "held-out unit count over 100", ">", 100.0)\n'
        'ev.lock("F3", "the held-out units are few", "held-out share", "<", 1.0)\n'
        'ev.validate("F1", lambda ids: float(len(ids)), s.holdout_ids)\n'
        'ev.validate("F2", lambda ids: float(len(ids)), s.holdout_ids)\n'
        'ev.validate("F3", lambda ids: len(ids) / len(units), s.holdout_ids)\n'
        'ev.exploratory("F4", "an exploratory structure")\n')


def script(name, text):
    Path("output", name).write_text(text)
    subprocess.run([sys.executable, f"output/{name}"], check=True)


def report(ids):
    parts = ["# Result\n\nThe fake agent's report for the adapter test.\n\n"]
    for n, fid in enumerate(ids, start=1):
        tested = fid in ("F1", "F2", "F3")
        label = "tested" if tested else "exploratory (not separated)"
        if tested and CITE == "none":  # its result table by path (the delivery contract wants a result)
            where = f"Result: output/evidence/{fid}/validation_result.csv; script: output/analysis.py.\n\n"
        else:
            record = "validation_result.json" if tested else "exploratory.json"
            where = f"Result: output/evidence/{fid}/{record}; script: output/analysis.py.\n\n"
        parts.append(f"## Finding {n} ({fid}, {label}): structure {fid}\n\n" + where)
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

    if kind == "split":
        script("split_units.py", SPLIT)
    elif kind == "main":
        script("lock_and_validate.py", MAIN)
        Path("output/analysis.py").write_text("print('the fake analysis')\n")
        report(["F1", "F2", "F3", "F4"])
        if MODE == "finalize":
            ev.finalize()
            state["main_lines"] = [l for l in Path("output/Result.md").read_text().splitlines()
                                   if l.startswith("Records (evkit):")]
    elif kind == "discovery":
        ev.exploratory("F5", "a structure found in the discovery turn")
        report(["F1", "F2", "F3", "F5"])  # drops F4 (and, after a finalize, the records lines): the check asks back
    elif kind == "referee":
        ev.exploratory("F6", "a narrower version of F2")
        report(["F1", "F6", "F3", "F4", "F5"])  # replaces the tested F2: the check asks for it back
    elif kind == "check" and state.get("last") == "discovery":
        report(["F1", "F2", "F3", "F4", "F5"])  # restored
        if "evkit.finalize()" in prompt:
            ev.finalize()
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


def item(fid):
    return f"; validation result `output/evidence/{fid}/validation_result.json`"


CODE_FINAL = "Records (evkit): code `output/evidence/evkit.py`, `output/split_units.py`, `output/lock_and_validate.py`"
CODE_EARLY = "Records (evkit): code `output/split_units.py`, `output/lock_and_validate.py`"
FINAL = {"1": CODE_FINAL + item("F1") + ".", "3": CODE_FINAL + item("F3") + "."}  # F1 and F3; F6, F4, F5 cite nothing
EARLY = {str(n): CODE_EARLY + item(f"F{n}") + "." for n in (1, 2, 3)}


@pytest.fixture()
def service(tmp_path):
    def start(kit, out):
        name = "evkit-adapter-test-" + secrets.token_hex(6)
        proc = subprocess.Popen([sys.executable, "-B", str(kit / "evkit_ledgerd.py"), "--socket", name, "--out", str(out)],
                                stdout=subprocess.PIPE, text=True)
        proc.stdout.readline()
        procs.append(proc)
        return name

    procs = []
    yield start
    for proc in procs:
        proc.kill()
        proc.wait()


def run_adapter(base, socket_name, mode, adapter=ADAPTER, kit=HERE, cite="none"):
    if not adapter.exists() or not (adapter.parent / "common.py").exists():
        pytest.skip(f"adapter or its common.py not found at {adapter} (set FINAL_ADAPTER)")
    ws, rt, bin_dir = base / "workspace", base / "runtime", base / "bin"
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
        "EVKIT_DIR": str(kit),
        "EVKIT_LEDGER_SOCKET": socket_name,
        "FAKE_OS_LOG": str(base / "prompts.jsonl"),
        "FAKE_OS_STATE": str(base / "state.json"),
        "FAKE_MODE": mode,
        "FAKE_CITE": cite,
    }
    env.pop("EVKIT_PROTOCOL", None)  # the adapter's default protocol file in EVKIT_DIR
    done = subprocess.run(
        [sys.executable, "-B", str(adapter), "--workspace", str(ws), "--prompt-file", str(ws / "LaunchPrompt.md"),
         "--model", "fake-model", "--runtime-root", str(rt), "--max-continuations", "2", "--review-continuations", "2"],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    receipt = json.loads((rt / "openscience" / "adapter_receipt.json").read_text())
    prompts = [json.loads(line) for line in (base / "prompts.jsonl").read_text().splitlines()]
    state = json.loads((base / "state.json").read_text())
    return done, receipt, prompts, rt / "openscience", ws / "output", state


def lines_of(out):
    return [l for l in (out / "Result.md").read_text().splitlines() if l.startswith("Records (evkit):")]


def final_checks(out, receipt, root_ledger, marker="evkit.validate.records", kit=HERE):
    """The harness copied evkit.py before its finalize: the final lines cite it and each separated finding's result."""
    ev = receipt["evidence"]
    assert ev["harness_finalize_exit_code"] == 0 and "evkit_copy_error" not in ev and ev["validations"] == 3
    assert (out / "evidence" / "evkit.py").read_bytes() == (kit / "evkit.py").read_bytes()
    version = hashlib.sha256((out / "Result.md").read_bytes()).hexdigest()
    for p in (out / "evidence").glob("*/validation_receipt.json"):
        r = json.loads(p.read_text())
        assert r["final_asserted_version_id"] == version and r["participant_execution_receipt_marker"] == marker
    events = [json.loads(l) for l in root_ledger.read_text().splitlines()]
    written = [e for e in events if e["event"] == "records_lines_written"]
    assert [e for e in events if e["event"] == "final_asserted"][-1]["version"] == version
    return events, written[-1]["lines"]


def test_plain_agent_without_paths_gets_the_validation_result_item(tmp_path, service):
    done, receipt, prompts, rt, out, _state = run_adapter(tmp_path, service(HERE, tmp_path / "root.jsonl"), "plain")
    assert done.returncode == 0, (done.stderr[-1000:], [t.get("validation_errors") for t in receipt["turns"]])
    assert [t["phase"] for t in receipt["turns"]] == [
        "split", "agent", "discovery", "discovery", "selfreview", "referee", "referee"
    ]
    assert [p["kind"] for p in prompts] == ["split", "main", "discovery", "check", "selfreview", "referee", "check"]
    checks = receipt["report_check"]
    assert checks["agent"]["outcome"] == "passed" and checks["selfreview"]["outcome"] == "passed"
    assert checks["discovery"]["checks"][0]["violations"] == ["b:missing:F4"]
    assert [c["violations"] for c in checks["referee"]["checks"]] == [["a:missing:F2"], ["a:missing:F2"]]
    assert receipt["evidence_protocol"] == str(HERE / "EVIDENCE_PROTOCOL.md")
    assert lines_of(out) == [FINAL["1"], FINAL["3"]]
    events, written = final_checks(out, receipt, tmp_path / "root.jsonl")
    assert written == FINAL
    assert len([e for e in events if e["event"] == "final_asserted"]) == 1  # only the harness finalized


def test_finalizing_agent_gets_the_records_points_and_its_lines_carry_the_item(tmp_path, service):
    done, receipt, prompts, rt, out, state = run_adapter(tmp_path, service(HERE, tmp_path / "root.jsonl"), "finalize")
    assert done.returncode == 0, (done.stderr[-1000:], [t.get("validation_errors") for t in receipt["turns"]])
    assert [p["kind"] for p in prompts] == ["split", "main", "discovery", "check", "selfreview", "referee", "check"]
    assert state["main_lines"] == [EARLY["1"], EARLY["2"], EARLY["3"]]  # the item is there before the harness's copy
    checks = receipt["report_check"]
    assert checks["discovery"]["checks"][0]["violations"] == ["b:missing:F4"] + ["records:missing:None"] * 3
    assert checks["discovery"]["outcome"] == "fixed_after_continuation"
    assert checks["discovery"]["checks"][1]["violations"] == []
    full = json.loads((rt / "report_check-03.json").read_text())
    assert full["end"]["records"]["finalized"] is True
    assert full["end"]["records"]["expected"] == {**EARLY, "4": None}
    assert lines_of(out) == [FINAL["1"], FINAL["3"]]
    events, written = final_checks(out, receipt, tmp_path / "root.jsonl")
    assert written == FINAL
    assert len([e for e in events if e["event"] == "final_asserted"]) == 3  # main turn, the discovery fix, the harness


def test_cited_by_path_the_lines_are_first_form_lines(tmp_path, service):
    """With every tested finding's validation_result.json cited by path, the adapter writes lines without the
    validation-result item: the lines of the first form of the records line."""
    done, receipt, prompts, rt, out, _state = run_adapter(tmp_path, service(HERE, tmp_path / "root.jsonl"), "plain",
                                                          cite="path")
    assert done.returncode == 0, (done.stderr[-1000:], [t.get("validation_errors") for t in receipt["turns"]])
    assert lines_of(out) == [CODE_FINAL + "."] * 2

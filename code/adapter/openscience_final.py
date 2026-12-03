#!/usr/bin/env python3
# Derived from TruthInsightBench's OpenScience adapter (agents/adapters/openscience.py, Apache-2.0); the changes are
# described below and in THIRD_PARTY_NOTICES.md.
"""OpenScience 2.0.1 adapter of the final system: the evidence protocol whose kit also writes a records line.

It drives one OpenScience session through these phases (runtime/ below is <runtime root>/openscience, outside the
workspace; code/ is the folder that holds adapter/, kit/ and referee/):

  1. Split turn. Before the task's launch prompt, the agent reads only metadata, schemas and unit identifiers,
     chooses the independent units of the data and holds some out with evkit.split, or, when no level of the data
     has enough units, calls evkit.no_split with every candidate level and its number of units. No delivery is due
     yet, so this turn has no validation loop.
  2. Main turn. The task's launch prompt continues the same session.
  3. Discovery turn, with EVK_DISCOVERY=1. The agent looks for structure its registered findings do not cover and
     may add exploratory findings, only into free places.
  4. Review, chosen by REF_MODE: "selfreview" (a self-review turn), "referee" (the referee and a revision turn),
     "combo" (the self-review turn, then the referee and the revision turn), empty (no review). The referee is
     REF_SCRIPT (default code/referee/referee.py), a separate process with the same model, run with --protocol
     REF_PROTOCOL (default severity), with --pack when REF_PACK=1, and for at most 4,800 seconds. It writes
     output/verification/REFEREE.md; without that report the delivery stands as it is. Otherwise the revision turn
     asks the agent to revise output/Result.md against the referee's report.

The protocol text (EVKIT_PROTOCOL, default EVKIT_DIR/EVIDENCE_PROTOCOL.md; EVKIT_DIR defaults to
code/kit/evkit_records) is added to OpenScience's system prompt through the global config's `instructions`, and the
agent's Python can import evkit (EVKIT_DIR on PYTHONPATH), which writes its records under the workspace's
output/evidence. The kit's split guard plugin (EVKIT_DIR/split_guard.ts) records every tool call with its time in
runtime/split_guard_ledger.jsonl, stops shell commands that compute statistics of the data until a split is
recorded, and refuses commands that would delete or rewrite the records. evkit also appends every event to
EVKIT_MIRROR (runtime/evkit_mirror.jsonl) and reads that copy as the ledger, so removing records under
output/evidence changes nothing; when the runner sets EVKIT_LEDGER_SOCKET, evkit also sends each event to the run's
ledger service. When OS_CONTEXT_LIMIT is set, the model's registered limits come from OS_CONTEXT_LIMIT and
OS_OUTPUT_LIMIT (default 32768): the served context instead of the 32,768/8,192 tokens that `openscience local add`
gives a local model.

After every agent turn other than the split turn, the harness runs the benchmark's validate_output.py and the kit's
report check, EVKIT_DIR/report_check.py. The report check maps the findings of output/Result.md to evkit ids by their
path references and reads their tiers from the run's ledger. A tested finding in the report at the start of a phase
stays the main finding of a section (one the referee judged circular may move to a "Withdrawn tested findings"
section with its held-out result), the discovery turn keeps every finding, and "exploratory (not separated)" sits
only on exploratory ids. A violation gets one continuation turn that lists exactly what to fix. Every check goes to
runtime/report_check-NN.json and each phase's outcome to the receipt's report_check; an error inside the check never
changes the run's outcome. A delivery that fails validation gets continuation turns of its own, at most
--max-continuations in the main turn and --review-continuations in each later phase.

The prompts keep the records append-only and a tested finding's locked rule and held-out result as recorded. The
self-review and revision prompts keep a tested finding under its number and narrow its text, and never replace it by
an exploratory one.

Before each phase after the main turn the harness keeps a snapshot of the validated delivery. If the phase fails (for
example on the context limit) or ends with a delivery that fails validation, the delivery from before it is
restored: that phase's evidence files are kept under runtime/evidence_discarded_<step>/, its ledger events are
appended to the restored ledger and a discarded_by_harness event goes to evkit's ledger, so that an analysis of
held-out units stays on record. After a failed discovery turn whose restored delivery validates, the reviews still
run; after a failed review phase the run ends with the restored delivery.

The referee runs without evkit, the mirror, the ledger service and the split guard's ledger, so its own code cannot
write into the agent's records. After the last turn the harness runs evkit.finalize(), which stamps every validation
receipt with the final report's hash and time (keeping earlier stamps), keeps a copy of evkit.py next to the records
(output/evidence/evkit.py) and summarises the records in the receipt, runtime/adapter_receipt.json.

The records line. When evkit.finalize() runs, the kit writes a records line at the end of each finding section of
output/Result.md: it cites, by path, the code the run used to validate the finding and, for a finding whose last
error-free validation counted as separated, output/evidence/F<k>/validation_result.json, unless the section already
cites that file by path. A finding with nothing to cite gets no line. The report check after every turn gets the
output directory and the records rule (records=True): once evkit.finalize() has run, every finding section must
carry exactly the records line that evkit computes, and a missing or edited line is a violation that gets the
phase's one continuation turn. At the end of the run the harness copies evkit.py next to the records before its final
evkit.finalize(), so that the records lines written by finalize can cite output/evidence/evkit.py.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from common import (
    continuation_prompt,
    executable,
    model_endpoint,
    output_validation,
    redact_secret_tree,
    require_version,
    write_json,
)


EXPECTED_VERSION = "2.0.1"
CODE_DIR = Path(__file__).resolve().parent.parent  # the folder that holds adapter/, kit/ and referee/
REFEREE_SCRIPT = os.environ.get("REF_SCRIPT", str(CODE_DIR / "referee" / "referee.py"))
EVKIT_DIR = Path(os.environ.get("EVKIT_DIR", str(CODE_DIR / "kit" / "evkit_records")))
EVKIT_PROTOCOL = Path(os.environ.get("EVKIT_PROTOCOL", str(EVKIT_DIR / "EVIDENCE_PROTOCOL.md")))
DISCOVERY = os.environ.get("EVK_DISCOVERY", "") == "1"
SPLIT_PROMPT = """Before the task's analysis begins: following the evidence protocol in your instructions, read ResearchObjective.md, DATA_GUIDE.md and data_manifest.json, and look only at the layout, column names and unit identifiers of the data files. Choose the independent units of the data and hold out about 30% of them with evkit.split, in a script output/split_units.py that loads only the unit identifiers, and run it. Use evkit.no_split only when no level of the data has 8 or more independent units: then call evkit.no_split(reason, levels={...}) in that script instead, with every candidate level of units and its number of units. When some structures have few units and others many, split the data that have units and report the few-unit structures as exploratory. Do not compute any statistic of outcomes or relationships in this turn, and do not start the analysis. Reply with the units you chose and the split you recorded."""

REVIEWER = {
    "severity": "An independent referee has re-tested each of your registered findings on the task data with its own code.",
    "free": "An independent reviewer has checked each of your registered findings, running its own code on the task data.",
    "read": "An independent reviewer has examined each of your registered findings by reading your code, your results and the data files.",
}

# The revision prompt after the referee alone (REF_MODE=referee).
REFEREE_PROMPT = """Continue the same task. {reviewer} Read `output/verification/REFEREE.md` and, where useful, the files it cites under `output/verification/`. Then revise `output/Result.md` so that every statement matches the evidence:

- If a finding was refuted, correct it, narrow it, or withdraw it. If the data support a negative or null result instead, you may register that result as a finding.
- If a finding is fragile, state the boundary within which it holds.
- If a finding is circular (guaranteed by how the analysis selected, defined or fitted things), say so and do not present it as evidence. A mathematical result about the objects the task studies that the referee verified remains a valid finding.
- For each finding, cite the executed tests that bear on it (robustness, comparison with a null model or simple baseline, negative control, alternative explanation, separated validation) with exact paths, and report their results, including unfavourable ones.
- You may run further analyses where a check is missing or where you disagree with the referee; if you disagree, give the counter-evidence.

Keep 2 to 5 registered findings. Then run `python3 validate_output.py output` and fix any delivery errors."""

# The revision prompt after the self-review turn and the referee (REF_MODE=combo).
REFEREE_PROMPT_COMBO = """Continue the same task. {reviewer} Read `output/verification/REFEREE.md` and, where useful, the files it cites under `output/verification/`. Then revise `output/Result.md` so that every statement matches the evidence:

- If a test with adequate power refuted a finding, correct its text or narrow it to the part that survives, and state the boundary: where it holds and where it does not. A tested finding's locked rule and held-out result stay as recorded. Keep a tested finding under its number and narrow its text; if the narrowed version needs new numbers, add them to the same section with `ev.final_numbers` on all units, labelled as such. Never replace a tested finding by an exploratory one. Withdraw an exploratory finding only if no defensible version survives; if the data show a different structure instead (a peak in the middle, a reversal between groups, a null result), register that structure as a finding of its own in a free place (with `ev.exploratory` when it was not tested on held-out units) rather than describing it only in a withdrawal note.
- If a finding is fragile, or a test was inconclusive, keep the finding and state the boundary within which it holds and the evidence on each side.
- If a finding is circular (guaranteed by how the analysis selected, defined or fitted things), say so and do not present it as evidence. A mathematical result about the objects the task studies that the referee verified remains a valid finding. A tested finding the referee judged circular leaves the numbered findings for a section headed "Withdrawn tested findings" (a plain heading, not a finding heading) that names its id and gives its held-out result with a link to output/evidence/<id>/validation_result.json; number the remaining findings consecutively.
- For each finding, cite the executed tests that bear on it (robustness, comparison with a null model or simple baseline, negative control, alternative explanation, separated validation) with exact paths, and report their results, including unfavourable ones.
- You may run further analyses where a check is missing or where you disagree with the referee; if you disagree, give the counter-evidence. The evidence records are append-only: add to them, never remove them.

Keep 2 to 5 registered findings. Then run `python3 validate_output.py output` and fix any delivery errors."""

DISCOVERY_PROMPT = """Continue the same task. Before your findings are reviewed, look for structure in the data that your registered findings do not yet cover: counts and ranges of the whole dataset, heterogeneity between groups or units, composition and dominant categories, monotone relations with each design variable, interactions and reversals between subgroups, onsets and thresholds along ordered variables, agreement between two measurements. Check them on all units. Add new findings only into free places (five findings in total); do not remove or renumber any existing finding. A finding formed now is exploratory (`ev.exploratory`, recorded as not separated), with its numbers on all units (`ev.final_numbers`), its evidence (`ev.evidence_suite`) and a next-test rule, and is labelled "exploratory (not separated)" in `output/Result.md`. Do not lock or validate findings in this turn. Number new findings after the existing ones. Leave the findings you have already tested as they are. The evidence records are append-only: add to them, never remove them. Then run `python3 validate_output.py output` and fix any delivery errors."""

SELFREVIEW_PROMPT = """Continue the same task. Before finishing, review your registered findings critically against the public task contract. For each finding, check that its robustness check, its comparison with a null model or simple baseline, its alternative explanations and its falsification test are present, executed where required, and reported accurately, and that the finding is stated no more strongly than the evidence allows. Revise `output/Result.md`, running further analyses where something is missing or overstated. The evidence records are append-only: a tested finding's locked rule and held-out result stay as recorded; add to the records, never remove them. Keep a tested finding under its number and narrow its text; if the narrowed version needs new numbers, add them to the same section with `ev.final_numbers` on all units, labelled as such. Never replace a tested finding by an exploratory one; record a new structure under a new id with `ev.exploratory`, in a free place.

Keep 2 to 5 registered findings. Then run `python3 validate_output.py output` and fix any delivery errors."""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--prompt-file", required=True, type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--runtime-root", required=True, type=Path)
    parser.add_argument("--max-continuations", type=int, default=8)
    parser.add_argument("--review-continuations", type=int, default=4)
    args = parser.parse_args()

    mode = os.environ.get("REF_MODE", "").strip()
    binary = executable("TIB_OPENSCIENCE_BIN", "openscience")
    require_version([binary, "--version"], EXPECTED_VERSION, "OpenScience")
    workspace = args.workspace.resolve()
    runtime = args.runtime_root.resolve() / "openscience"
    xdg = {name: runtime / name for name in ("config", "data", "state", "cache")}
    for path in xdg.values():
        path.mkdir(parents=True, exist_ok=True)
    base_url, api_key = model_endpoint()
    env = {
        **os.environ,
        "HOME": str(runtime),
        "XDG_CONFIG_HOME": str(xdg["config"]),
        "XDG_DATA_HOME": str(xdg["data"]),
        "XDG_STATE_HOME": str(xdg["state"]),
        "XDG_CACHE_HOME": str(xdg["cache"]),
        # evkit for the agent's Python, writing under this workspace's output/evidence
        "PYTHONPATH": os.pathsep.join(p for p in (str(EVKIT_DIR), os.environ.get("PYTHONPATH", "")) if p),
        "EVKIT_OUTPUT": str(workspace / "output"),
        "SPLIT_GUARD_LEDGER": str(runtime / "split_guard_ledger.jsonl"),
        # every evkit event is also appended here, outside the workspace; evkit reads it as the ledger
        "EVKIT_MIRROR": str(runtime / "evkit_mirror.jsonl"),
    }
    # the referee reviews independently: its own code gets no evkit and cannot write into the agent's records
    referee_env = {
        k: v
        for k, v in env.items()
        if k not in ("EVKIT_OUTPUT", "PYTHONPATH", "SPLIT_GUARD_LEDGER", "EVKIT_MIRROR", "EVKIT_LEDGER_SOCKET")
    }
    if os.environ.get("PYTHONPATH"):
        referee_env["PYTHONPATH"] = os.environ["PYTHONPATH"]
    receipt = {
        "schema": "truthinsightbench-openscience-adapter-receipt",
        "release": "V1.0",
        "review_mode": mode or "none",
        "evidence_protocol": str(EVKIT_PROTOCOL),
        "discovery_turn": DISCOVERY,
        "max_continuations": args.max_continuations,
        "turns": [],
        "review": {},
    }

    def report_check_module():
        """EVKIT_DIR/report_check.py, the kit's report check (None when it cannot be loaded)."""
        if str(EVKIT_DIR) not in sys.path:
            sys.path.append(str(EVKIT_DIR))
        try:
            import report_check
        except Exception:
            return None
        return report_check

    def report_state() -> dict:
        """The report's findings mapped to evkit ids, with the tiers of the run's root ledger."""
        try:
            check = report_check_module()
            if check is None:
                return {"error": f"report_check.py not loadable from {EVKIT_DIR}"}
            events, source = check.read_ledger(
                env.get("EVKIT_LEDGER_SOCKET"),
                runtime / "evkit_mirror.jsonl",
                workspace / "output" / "evidence" / "event_ledger.jsonl",
            )
            report = workspace / "output" / "Result.md"
            text = report.read_text(encoding="utf-8", errors="replace") if report.is_file() else ""
            return {**check.snapshot(text, events, output_dir=workspace / "output"), "ledger_source": source}
        except Exception as error:  # the check never changes the run's outcome
            return {"error": f"{type(error).__name__}: {error}"}

    def report_check_turn(start: dict, phase: str, referee: bool, number: int) -> dict:
        """This turn's report against the report at the start of its phase (runtime/report_check-NN.json)."""
        end = report_state()
        if "error" in start or "error" in end:
            result = {"passed": True, "error": start.get("error") or end.get("error")}
        else:
            try:
                referee_text = None
                if referee:
                    path = workspace / "output" / "verification" / "REFEREE.md"
                    referee_text = path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""
                result = report_check_module().check(
                    start, end, discovery=phase == "discovery", referee_text=referee_text, records=True
                )
            except Exception as error:
                result = {"passed": True, "error": f"{type(error).__name__}: {error}"}
        write_json(runtime / f"report_check-{number:02d}.json", {**result, "phase": phase, "start": start, "end": end})
        return result

    def run_phase(prompt: str, continue_first: bool, max_continuations: int, phase: str, referee: bool = False) -> int:
        # After every turn, next to validate_output.py, the report check: a violation gets one continuation turn that
        # lists exactly what to fix (beyond the validation continuations); the outcome is recorded either way.
        start = report_state()
        record = receipt.setdefault("report_check", {}).setdefault(phase, {"continued": False, "checks": []})
        turns = failures = 0
        while True:
            command = [
                binary,
                "run",
                "--model",
                f"truthinsightbench/{args.model}",
                "--agent",
                "research",
                "--format",
                "json",
            ]
            if continue_first or turns:
                command.append("--continue")
            command.append(prompt)
            completed = subprocess.run(command, cwd=workspace, env=env)
            turns += 1
            number = len(receipt["turns"]) + 1
            validation = output_validation(workspace, runtime / f"validation-{number:02d}.json")
            check = report_check_turn(start, phase, referee, number)
            violations = [f"{v['rule']}:{v.get('kind')}:{v.get('id')}" for v in check.get("violations", [])]
            receipt["turns"].append(
                {
                    "turn": number,
                    "phase": phase,
                    "platform_exit_code": completed.returncode,
                    "output_validation_passed": validation.get("passed") is True,
                    "validation_errors": validation.get("errors", []),
                    "report_check_passed": check.get("passed") is not False,
                    "report_check_violations": violations,
                }
            )
            record["checks"].append(
                {
                    "turn": number,
                    "passed": check.get("passed") is not False,
                    "violations": violations,
                    **({"error": check["error"]} if check.get("error") else {}),
                }
            )
            write_json(runtime / "adapter_receipt.json", receipt)
            if completed.returncode:
                record["outcome"] = "phase_failed"
                write_json(runtime / "adapter_receipt.json", receipt)
                return completed.returncode
            if validation.get("passed") is True:
                if check.get("passed") is not False:
                    record["outcome"] = "fixed_after_continuation" if record["continued"] else "passed"
                elif record["continued"]:
                    record["outcome"] = "violations_remain"
                else:
                    record["continued"] = True  # the one continuation turn for the report check
                    prompt = report_check_module().fix_prompt(check, referee_turn=referee)
                    continue
                write_json(runtime / "adapter_receipt.json", receipt)
                return 0
            failures += 1
            if failures > max_continuations:
                record["outcome"] = "validation_failed"
                write_json(runtime / "adapter_receipt.json", receipt)
                return 2
            prompt = continuation_prompt(validation.get("errors", []))

    def close_evidence() -> None:
        evidence = workspace / "output" / "evidence"
        if not evidence.is_dir():
            receipt["evidence"] = {"present": False}
            write_json(runtime / "adapter_receipt.json", receipt)
            return
        info = {"present": True}
        try:  # first: the kit's code goes next to the records, so that the records lines finalize writes can cite it
            shutil.copy2(EVKIT_DIR / "evkit.py", evidence / "evkit.py")
        except Exception as error:
            info["evkit_copy_error"] = f"{type(error).__name__}: {error}"
        try:  # then: stamp every validation receipt with the final report, whatever the agent did last
            info["harness_finalize_exit_code"] = subprocess.run(
                [sys.executable, "-c", "import evkit; evkit.finalize()"], cwd=workspace, env=env, timeout=300
            ).returncode
        except Exception as error:
            info["harness_finalize_error"] = f"{type(error).__name__}: {error}"
        try:
            shutil.copy2(EVKIT_DIR / "evkit.py", evidence / "evkit.py")
            mirror = runtime / "evkit_mirror.jsonl"
            info["mirror_events"] = len(mirror.read_text().splitlines()) if mirror.exists() else 0
            receipts = [json.loads(p.read_text()) for p in evidence.glob("*/validation_receipt.json")]
            info.update(
                findings=sorted(p.name for p in evidence.iterdir() if p.is_dir()),
                validations=len(receipts),
                separated=sum(1 for r in receipts if r.get("separated")),
                supported=sum(1 for r in receipts if r.get("outcome_status_classification") == "scientific_support"),
            )
        except Exception as error:
            info["summary_error"] = f"{type(error).__name__}: {error}"
        receipt["evidence"] = info
        write_json(runtime / "adapter_receipt.json", receipt)

    def keep_discarded_evidence(step: str, restore_step) -> None:
        """Roll back to the delivery before `step`, keeping that step's evidence under runtime/ and its ledger
        events on record in the restored ledger."""
        evidence = workspace / "output" / "evidence"
        ledger = evidence / "event_ledger.jsonl"
        before = ledger.read_text().splitlines() if ledger.exists() else []
        kept_under = runtime / f"evidence_discarded_{step}"
        if evidence.is_dir():
            shutil.rmtree(kept_under, ignore_errors=True)
            shutil.copytree(evidence, kept_under, symlinks=True)
        restore_step()
        after = set(ledger.read_text().splitlines()) if ledger.exists() else set()
        lost = [line for line in before if line not in after]
        if lost:
            ledger.parent.mkdir(parents=True, exist_ok=True)
            with open(ledger, "a") as f:
                for line in lost:
                    f.write(line + "\n")

    try:
        configured = subprocess.run(
            [
                binary,
                "local",
                "add",
                "--url",
                f"{base_url.removesuffix('/v1')}/v1",
                "--model",
                args.model,
                "--id",
                "truthinsightbench",
                "--key",
                api_key,
                "--default",
            ],
            cwd=workspace,
            env=env,
        )
        if configured.returncode:
            return configured.returncode
        config_path = xdg["config"] / "openscience" / "openscience.jsonc"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config["instructions"] = [str(EVKIT_PROTOCOL)]
        config["plugin"] = [(EVKIT_DIR / "split_guard.ts").as_uri()]
        if os.environ.get("OS_CONTEXT_LIMIT"):  # the served context instead of OpenScience's 32,768/8,192
            config["provider"]["truthinsightbench"]["models"][args.model]["limit"] = {
                "context": int(os.environ["OS_CONTEXT_LIMIT"]),
                "output": int(os.environ.get("OS_OUTPUT_LIMIT", "32768")),
            }
        config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

        started = time.time()  # the split turn: no delivery is due yet, so no validation loop
        split_turn = subprocess.run(
            [binary, "run", "--model", f"truthinsightbench/{args.model}", "--agent", "research", "--format", "json",
             SPLIT_PROMPT],
            cwd=workspace,
            env=env,
        )
        receipt["turns"].append({
            "turn": 1,
            "phase": "split",
            "platform_exit_code": split_turn.returncode,
            "seconds": round(time.time() - started, 1),
            "split_recorded": any((workspace / "output" / "evidence").glob("split_manifest_*.json")),
        })
        write_json(runtime / "adapter_receipt.json", receipt)
        code = run_phase(args.prompt_file.read_text(encoding="utf-8"), True, args.max_continuations, "agent")
        steps = {"selfreview": ["selfreview"], "referee": ["referee"], "combo": ["selfreview", "referee"]}.get(mode, [])
        if DISCOVERY:
            steps = ["discovery", *steps]
        if code or not steps:
            return code
        output = workspace / "output"

        def restore(snapshot: Path) -> None:
            for child in output.iterdir():
                if child.name == "verification":
                    continue
                if child.is_dir() and not child.is_symlink():
                    shutil.rmtree(child, ignore_errors=True)
                else:
                    child.unlink(missing_ok=True)
            for child in snapshot.iterdir():
                if child.name == "verification":
                    continue
                if child.is_dir() and not child.is_symlink():
                    shutil.copytree(child, output / child.name, symlinks=True)
                else:
                    shutil.copy2(child, output / child.name)

        for index, step in enumerate(steps):
            # Snapshot the validated delivery before each review step: if the step crashes (for example on the 32k
            # context limit) or ends with a delivery that fails validation, the delivery from before it stands.
            snapshot = runtime / (
                "pre_discovery_output" if step == "discovery" else
                "pre_review_output" if index == 0 or steps[index - 1] == "discovery" else f"pre_{step}_output"
            )
            shutil.rmtree(snapshot, ignore_errors=True)
            shutil.copytree(output, snapshot, symlinks=True)
            prompt = DISCOVERY_PROMPT if step == "discovery" else SELFREVIEW_PROMPT
            if step == "referee":
                started = time.time()
                protocol = os.environ.get("REF_PROTOCOL", "severity").strip() or "severity"
                command = [sys.executable, REFEREE_SCRIPT, "--workspace", str(workspace), "--model", args.model,
                           "--base-url", base_url, "--api-key", api_key, "--python", sys.executable,
                           "--ledger", str(runtime / "referee_ledger.jsonl"), "--protocol", protocol]
                if os.environ.get("REF_PACK", "") == "1":
                    command.append("--pack")
                try:
                    referee_code = subprocess.run(command, cwd=workspace, env=referee_env, timeout=4800).returncode
                except subprocess.TimeoutExpired:
                    referee_code = "timeout"
                report = output / "verification" / "REFEREE.md"
                receipt["review"].update(referee_protocol=protocol, referee_exit_code=referee_code,
                                         referee_seconds=round(time.time() - started, 1), referee_report=report.is_file())
                write_json(runtime / "adapter_receipt.json", receipt)
                if not report.is_file():
                    break  # no referee report: the delivery stands as it is
                template = REFEREE_PROMPT_COMBO if mode == "combo" else REFEREE_PROMPT
                prompt = template.format(reviewer=REVIEWER.get(protocol, REVIEWER["severity"]))
            phase = step if mode == "combo" or step == "discovery" else "review"
            code = run_phase(prompt, True, args.review_continuations, phase, referee=step == "referee")
            if code:
                keep_discarded_evidence(step, lambda: restore(snapshot))
                subprocess.run(  # the discard on record in evkit's mirror too
                    [sys.executable, "-c", "import sys, evkit; evkit._event('discarded_by_harness', step=sys.argv[1])",
                     step], cwd=workspace, env=env, timeout=120)
                validation = output_validation(workspace, runtime / f"validation-restored-{step}.json")
                receipt["review"].update({f"restored_before_{step}": True, f"{step}_exit_code": code,
                                          f"restored_{step}_validation_passed": validation.get("passed") is True})
                if step == "discovery":
                    receipt["review"]["restored_pre_discovery_output"] = True
                elif index == 0 or steps[index - 1] == "discovery":
                    receipt["review"]["restored_pre_review_output"] = True
                write_json(runtime / "adapter_receipt.json", receipt)
                if step == "discovery" and validation.get("passed") is True:
                    continue  # the delivery from before the discovery turn stands; the reviews still run
                return 0 if validation.get("passed") is True else code
        return 0
    finally:
        try:
            close_evidence()
        except Exception as error:  # the harness step never changes the run's outcome
            receipt["evidence_error"] = f"{type(error).__name__}: {error}"
            write_json(runtime / "adapter_receipt.json", receipt)
        redact_secret_tree(runtime, [api_key])


if __name__ == "__main__":
    raise SystemExit(main())


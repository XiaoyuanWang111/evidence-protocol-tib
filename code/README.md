# Code of the three systems and the verifier

[Front page](../README.md) · [Results](../docs/results.md) · [Verifier](verifier/README.md)

The baseline, the protocol and the final system: the adapters that drive the agent, the kit the agent's code imports, the protocol text, the referee, the runner, the records-line tools, the readouts of the held-out confirmation and the readouts of choosing among runs. The final system is the protocol whose kit writes the records line; its control in the confirmation is the protocol without that line. The verifier across runs, its planted worlds and its readings are in `verifier/`, with their own [README](verifier/README.md). No task data, run or benchmark file is here. `SHA256SUMS` lists every file.

## A run of the final system

The agent is OpenScience 2.0.1 with DeepSeek-V4-Flash, registered with a 262,144-token context and a 32,768-token output limit. The adapter (`adapter/openscience_final.py`) drives one session through six phases:

| # | Phase | What happens |
|---|---|---|
| 1 | Split turn | Before the task prompt, the agent reads only metadata, schemas and unit identifiers, chooses the independent units and sets some aside with `evkit.split` (or records with `evkit.no_split` why no level has enough units). |
| 2 | Main turn | The benchmark's own launch prompt, in the same session. The protocol text is in the system prompt; the agent's Python can import `evkit`. |
| 3 | Discovery turn | The agent looks for structure its registered findings do not cover and may add exploratory findings. |
| 4 | Self-review turn | The agent checks its findings against the task contract. |
| 5 | Referee | `referee/referee.py`, a separate process with the same model. For each registered finding it names ways the finding could be wrong, registers a test and its decision rule, runs the test on the task data with its own code, and writes a verdict under `output/verification/`. It cannot import `evkit` or write into the agent's records. Its option of domain notes for the task, written by the model from the task description (`--pack`, `REF_PACK=1`), was off in every run and was not evaluated. |
| 6 | Revision turn | The agent reads the referee's report and revises `output/Result.md`. |

After every agent turn the harness runs the benchmark's `validate_output.py` and the kit's `report_check.py`; a violation gets one continuation turn that lists what to fix. After the last turn `evkit.finalize()` writes the belief ledger and the records line of each finding section.

Three parts run outside the agent's reach:

- **Split guard** (`split_guard.ts`, an OpenScience plugin) logs every tool call with its time to a ledger outside the workspace, stops shell commands that compute statistics of the data until a split is recorded, and refuses commands that would delete or rewrite the records.
- **Ledger service** (`evkit_ledgerd.py`, started by the runner) keeps a copy of the kit's events that the agent cannot write.
- **Audit** (`evkit_audit.py`, run after the run) writes one verdict per finding to `evkit_audit.json`.

The protocol (`adapter/openscience_protocol.py` with `kit/evkit/`) has the same phases and parts and differs only in the records line: its `finalize()` writes none, its report check has no rule about the line, and its protocol text lacks the sentence that announces it. The baseline (`adapter/openscience_baseline.py`) is the benchmark's OpenScience adapter with the same context limits and none of the above. [`examples/dev_run_earthscience_01/`](../examples/dev_run_earthscience_01/README.md) holds the files one run of the final system left behind.

## The protocol and the kit

`kit/evkit_records/EVIDENCE_PROTOCOL.md` is the text the agent gets, with a worked example. Its rules: hold out units before looking at outcomes; sweep candidate structures on the remaining units; for each finding to be tested, write a prediction and lock a decision rule; run each locked rule once on the held-out units; report numbers on all units; add stability evidence; register 4 to 5 findings, at least three of them tested; label the rest "exploratory (not separated)".

`kit/evkit_records/evkit.py` is the module behind `import evkit as ev`. It records each executed step under `output/evidence/` (time, hashes, exit code, code path, units used) and does not choose or judge a finding.

The records line is computed by the block between `# --- records core begin` and `# --- records core end`. The same block, byte for byte, is in `evkit.py`, `report_check.py` and `tools/records_line.py`, which applies the rule to a finished run. `tools/records_line_first_form.py` is the earlier form, whose line cites the validation code but not the validation result file; the records-line copies in the results were made with it.

## Files

| Path | Content |
|---|---|
| `kit/evkit_records/` | The final system's kit: `evkit.py`, `report_check.py`, the protocol text, `split_guard.ts`, `evkit_ledgerd.py`, `evkit_audit.py`, the worked example (`protocol_example_smoke.sh`) and tests. |
| `kit/evkit/` | The protocol's kit: the same files without the records line. |
| `adapter/` | `openscience_final.py`, `openscience_protocol.py`, `openscience_baseline.py`. Each imports `common.py` from the benchmark's `agents/adapters/` and is derived from the OpenScience adapter of [TruthInsightBench](https://github.com/TruthInsight-stack/TruthInsightBench) (Apache-2.0). |
| `referee/referee.py` | The referee of phase 5. Standard library only. |
| `runner/run_one.sh` | One run of one system on one task: the ledger service, the benchmark's `run_command.py` with the adapter and its settings, then the audit. |
| `tools/records_line.py` | Writes the final system's records line into the report of a finished run. |
| `tools/records_line_first_form.py` | The earlier form, whose line does not cite the validation result file. |
| `readouts/` | The readouts of the held-out confirmation. Registered before the runs: `confirmation_scores.py`, `records_check.py`, `records_check_heldout.py`, `guard_ledger_check.py`. Descriptive, written after the readout: `confirmation_scores_without_flagged_tasks.py`, `validation_result_citations.py`. Choosing among runs: `pooled_runs.py` (the oracle over several runs and the selectors that use no model), `model_selectors.py` (a model chooses by importance or by the results most runs share), `evidence_selectors.py` (the same with domain evidence from before the task), `consensus_curve.py` (descriptive), `novelty_item.py` (how far the rubric item of the search for prior art follows the card match in a set of scoring files) and `offline_item_runs.py` (run scores and their differences with and without that item). The selectors and `consensus_curve.py` take `--score without-novelty`, which reads the judge's scores without that item. Their outputs are in `sources/`. |
| `verifier/` | The verifier across runs: the rule, the contrast rule, the selections of grouping columns by domain evidence, the planted worlds, the readings that need no model (`readings/reproduce.py`), the model step that writes a finding's effect and the domain step that labels grouping columns. Needs the `verifier` dependency group. [`verifier/README.md`](verifier/README.md) has the formulas, the commands and its own file table. |

## Running one task

A run needs OpenScience 2.0.1; TruthInsightBench (its tasks, `agents/run_command.py`, `agents/adapters/common.py`, `validate_output.py`); a Python environment with the scientific stack for the agent's code; and an OpenAI-compatible endpoint serving the model on `127.0.0.1`.

```bash
export TIB_DIR=/path/to/TruthInsightBench
export AGENT_PYTHON_ENV=/path/to/python-env
export OPENSCIENCE_HOME=/path/to/openscience-2.0.1/package
export RUNS_DIR=/path/to/runs
export LEDGERS_DIR=/path/to/ledgers
bash code/runner/run_one.sh final EarthScience_01_glacial_fluvial_erosion 0
```

Arguments: `baseline`, `protocol` or `final`; the task; the seed; optionally the model name, the endpoint's port (default 8700) and a time limit in seconds. The run is written to `$RUNS_DIR/<system>/<task>/s<seed>/`. The script's header lists every setting and why it is there. Each agent runs under its own random user id via `setpriv`, which needs root; without root, drop that part and runs share one user.

The readouts read this layout: `READOUT_RUNS_ROOT` is `$RUNS_DIR`, `READOUT_LEDGERS_ROOT` is `$LEDGERS_DIR`, `READOUT_EVALS_ROOT` holds the judge's scores and `READOUT_TASK_LISTS` the development and held-out task lists. Each docstring gives the paths it expects.

## Tests

From each kit folder:

```bash
python -m pytest -q
node --experimental-strip-types test_split_guard.mjs split_guard.ts
node --experimental-strip-types test_split_guard_kit_name.mjs split_guard.ts
PYTHON=python bash protocol_example_smoke.sh
```

With Python 3.13.18, pytest 8.4.2, numpy 2.5.5, pandas 3.1.1, scipy 1.18.1 and Node 22.23.4 on Linux:

| Folder | pytest | Guard tests | Worked example |
|---|---|---|---|
| `kit/evkit/` | 121 passed, 3 skipped | both pass | exit 0 |
| `kit/evkit_records/` | 148 passed, 4 skipped | both pass | exit 0, ends `SMOKE OK` |

The skipped tests need the benchmark: one per folder runs its validator (`TIB_DIR`), and the adapter tests need its `common.py` beside the adapter.

## This code and the runs

The runs used this code under earlier names; here names, comments and docstrings follow the front page, code that served only systems not in this repository is removed, and `runner/run_one.sh` builds, item for item, the command the runs used. How the files here compare with the files that ran:

- **Python files.** As syntax trees without comments and docstrings and with the names mapped, the Python files equal the files that ran, except for a few strings renamed with the names (the kit's receipt markers `evkit.validate.records` and `evkit.validate.protocol`, the audit's `protocol_rules`, the guard's first ledger version `1.0`, the printed names of registered predictions), a kit-folder pattern restated for the new folder names and one help text of the referee.
- **Other checks.** The guard was compared line by line; the protocol text, the prompts and the guard's messages are unchanged byte for byte; on the same made-up run folders each readout prints what the one that ran does; the worked examples give the same output and the kits' tests pass.
- **What differs.** The module docstring of `evkit.py`, which the agent can read, differs from the one in the runs.
- **What cannot be checked.** No agent run was made with this folder's code, and the sha256 hashes fixed at registration are of the files as they ran, so these files cannot be checked against them; each readout that loads another file pins the hash of the file here.
- **Seeds kept.** Two readouts keep the fixed seed of their random stream as it ran, `BOOT_SEED` in `readouts/pooled_runs.py` and the generator's seed in `readouts/consensus_curve.py`; changing either would change the intervals and random picks they publish.

## Known limits

- The split guard's rule against pointing `PYTHONPATH` at another kit matches a kit folder only when its name is `evkit` followed by digits (the final system's guard also matches `evkit` itself), so the protocol's guard does not stop a path to `evkit_records`. In the 64 held-out runs of the confirmation, 32 of 10,168 logged calls set `PYTHONPATH`, none to a path that names a kit folder, and no report of the control holds a records line.
- `readouts/guard_ledger_check.py` cannot tell the protocol's kit folder, `evkit`, from the module name `evkit`; a final-system run that names that folder is counted only if it sets `PYTHONPATH`.
- The guard ledger stores truncated arguments, so the end of a long command is not on record.

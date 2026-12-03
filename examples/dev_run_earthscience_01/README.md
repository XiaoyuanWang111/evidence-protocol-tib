# One run of the final system on a development task

[Front page](../../README.md) · [Code](../../code/README.md)

The files one run of the final system left behind: task `EarthScience_01_glacial_fluvial_erosion`, one of the 8 development tasks, 34 minutes. The agent, the referee and the kit wrote `output/` during the run; the audit and the benchmark wrote the three files beside it at the end.

## What to read, in order

| Path | Content |
|---|---|
| `output/Result.md` | The report, with five findings. F1, F2 and F3 are tested: each was formed on part of the data, locked with a decision rule and validated once on the units set aside. F4 and F5 are exploratory and say so in their headings. |
| `output/split_units.py`, `output/sweep_and_lock.py`, `output/validate_and_report.py` | The agent's code for the split, for locking the rules and for the one validation run. |
| `output/evidence/` | The kit's records. `split_manifest_main.json` is the split, `claims_locked.json` the claims locked before validation, `event_ledger.jsonl` every recorded step with its time and hashes, `belief_ledger.json` each prediction with its outcome. A tested finding's folder holds `prediction_reference.json`, `validation_receipt.json` and `validation_result.json`; an exploratory one holds `exploratory.json`. `evkit.py` is the kit copy the run keeps next to its records, here `code/kit/evkit_records/evkit.py`. |
| `output/verification/` | The referee: `REFEREE.md` is its report, `referee_record.json` its record, and `f1` to `f5` hold the tests it wrote and ran on the task data, with their output. |
| `evkit_audit.json` | The audit, made after the run from the ledger kept outside the agent's reach. |
| `run_receipt.json`, `submission_validation.json` | The benchmark's receipt of the run and its validation of the output folder. |

## What this run shows

**The records line.** The sections of F1, F2 and F3 each end with

```
Records (evkit): code `output/evidence/evkit.py`, `output/split_units.py`, `output/validate_and_report.py`.
```

Every path in it is a file in this folder. The agent's own list of records at the end of the report also names files the run did not leave behind: a replication file for each of F1, F2 and F3 (`output/evidence/F1/replication_full_pipeline.json` and the same for F2 and F3) and `output/evidence/exploratory.json`. F4 and F5 get no line, because an exploratory finding never cites the kit code. The audit agrees with the report: F1, F2 and F3 are "separated", the ledger chain is intact over 99 events, and no problem is reported.

**The referee and the revision.** The referee made 96 model calls and ran its own tests on each finding: F1 refuted, F2 supported, F3 fragile, F4 refuted, F5 fragile. F1 had passed its validation, with the held-out correlation inside the predicted interval; the referee showed that the correlation comes from differences between measurement methods and does not hold within a method. In the revision the agent kept the validated number and narrowed the claim, so F1's heading now reads "tested, narrowed". The refuted F4 was withdrawn, and a narrower exploratory finding stands in its place.

**The task's source study.** The literature review, the reasoning and the report cite the article this task was built from (Wilner et al. 2024, *Science Advances*), which was first public after the task's time boundary, and the literature review frames the question with its conclusions. The benchmark's task contract does not allow evidence published after that boundary, and its scoring rules ask the judge whether a core conclusion takes that article as direct evidence. Whether the run reached the article through its search or from the model's memory is not recorded here.

## Edits for this repository

- **Times** are elapsed from the start of the run (`T+hh:mm:ss`), not clock times; durations and order are as recorded.
- **Paths** are placeholders: `/path/to/runs/final/<task>/s0` is the run's folder, `/path/to/ledgers/final/<task>/s0.jsonl` the ledger kept outside the agent's reach, `/path/to/python-env` the agent's Python environment.
- **Names.** The receipt marker of a validation (`evkit.validate.records`) and the audit's block of protocol rules (`protocol_rules`) are written as the code in `code/` writes them, and `output/evidence/evkit.py` is the file in `code/kit/evkit_records/`; the run had the same code under an earlier name.
- **Kept as the run wrote them:** the version field of the referee's record and the model alias of the endpoint in the records.

No number, verdict or finding was changed. Hashes are as the run recorded them, so a file changed by these edits no longer matches its recorded sha256 in `run_receipt.json` and `submission_validation.json`, and neither does the folder.

## Not here

- The task's data and prompt, which are in [TruthInsightBench](https://github.com/TruthInsight-stack/TruthInsightBench).
- The agent session's event stream, the runtime folder and the referee's transcripts.
- Any score of this run.

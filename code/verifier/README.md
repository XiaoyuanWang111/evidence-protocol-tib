# Code of the verifier across runs

[Front page](../../README.md) · [Code of the three systems](../README.md) · [Results](../../docs/results.md)

The verifier takes one finding at a time and decides whether the data refute it. A model step reads the finding's text and the public table and writes the claim and a function that computes the finding's effect. The rule computes that effect inside each level of every grouping column of the table and refutes the finding when the effect differs between the levels more than chance allows. It is measured against planted worlds, tables generated with known causes, whose answer key says which findings are artifacts and which are true.

## The rule

A grouping is a column with 3 to 50 distinct values, at least 2 rows per value at the median, and values that are not numbers or are whole numbers; columns that cut the rows the same way count once, and a column the claim itself compares is not tested. Its levels with at least 30 rows are used. For each level k:

- the effect θ_k on the level's rows and θ_(−k) on all other rows;
- standard errors se_k and se_(−k) from a stratified bootstrap: 100 replicates that resample rows with replacement inside every level, from a stream seeded by the sha256 of a fixed salt and the grouping's name; at least 80% of the replicates must be finite.

A level is usable when θ_k, θ_(−k), se_k and se_(−k) are finite and both standard errors positive; θ_(−k) and se_(−k) enter no formula below and serve otherwise only a variant of the rule that also tests the effect on the rows outside each level. A grouping is usable when at least 3 levels are and at most a third of its levels failed. Over its usable levels, with w_k = 1 / se_k²:

    θ_w = Σ w_k θ_k / Σ w_k        Q = Σ w_k (θ_k − θ_w)²        p_Q from chi-square with (levels − 1) degrees of freedom

Over the m usable groupings, p = min(1, m · min p_Q) (Bonferroni over the columns). The finding is refuted when p < 0.01, and inconclusive when no grouping is usable. The score Φ⁻¹(p) − Φ⁻¹(0.01) orders the findings for the area under the curve (higher keeps). Before any grouping, the effect must run twice on all rows with the same finite positive value, each call under 10 seconds.

Of the true findings that agent runs wrote, the rule refutes 0.076 [0.000, 0.228] on a random grouping with the batch sizes and, on one with the level sizes of the column nested in batch, 0.139 [0.014, 0.296], above its level 0.01 (findings 22 and 23 of [`docs/results.md`](../../docs/results.md)). A share refuted is therefore read against a random grouping with the same level sizes, not against 0.01.

The rule with the within-level test (`rule_or_within_level`) also refutes when, for some grouping, z_W = Σ w_k θ_k / √(Σ w_k) is below 1.96: the claimed direction does not hold within the levels.

## The contrast rule

From the same bootstrap replicates, with no further random draw, each grouping also gets:

    θ_crude = effect on every row with a level of the column, levels under 30 rows included
    θ_within = Σ w_k θ_k / Σ w_k        d = θ_crude − θ_within
    se_crude, se_d = standard deviations over the replicates of θ_crude* and of θ_crude* − θ_within* (weights fixed)
    z_crude = θ_crude / se_crude        z_d = d / se_d        z_within = Σ w_k θ_k / √(Σ w_k)

Over the m usable groupings with a finite z_d, a grouping refutes the finding when z_crude ≥ 1.96, min(1, m (1 − Φ(z_d))) ≤ 0.01 and z_within < 1.96: the effect on all rows is there, it exceeds the effect within the levels, and the effect within the levels is not established. `rule_or_contrast` refutes when either rule does.

## The planted worlds

A world is a cohort in six observed batches, told in one of several domain vocabularies: continuous predictors, binary groups, an outcome with linear effects of fixed sign (the true findings), one true effect modification, decoy variables with no effect, and a batch artifact, a variable that tracks the outcome with slope 0.24 in three of the six batches and not in the others. The task's table holds 1,200 of its units; three sealed parts hold new units of the same batches and units of new batches. Every random quantity comes from its own stream, seeded by the world's seed and a label.

The answer key holds every parameter, which variable plays which role, and the true discoveries under two estimands: units of new batches (the scientific truth, where the artifact is no effect) and units of the observed batches (where its association is real). Six scripted runs per world each write 4 to 6 findings as short text; the key gives each finding's structured claim and its class: `artifact`, `true`, `other_false` or `not_scored`. The readings that need no model build each finding's effect from its claim in the key.

| Setting | What departs from the base world |
|---|---|
| `base` | Nothing. |
| `weaker_artifact`, `stronger_artifact` | Artifact slope 0.12 or 0.36. |
| `artifact_in_one_batch`, `artifact_in_five_batches` | The artifact in 1 or 5 of the six batches. |
| `seven_groupings` | The base table with six more label columns: four decoys of 3, 5, 10 and 20 levels, one nested in batch, one crossed with it. |
| `true_effects_vary_by_a_quarter`, `true_effects_vary_by_a_half` | The slope of each true main effect (0.12) varies between batches with a standard deviation of 0.25 or 0.5 times its size; no batch changes its sign. |
| `true_effects_vary_strongly` | The same spread as by a half, on slopes of 0.24. |
| `artifact_between_batches` | One decoy variable and the outcome shift together between batches and stay unrelated within each; the expected slope pooled over the batches is 0.12. |

## The readings that need no model

They need numpy, pandas and scipy (`uv sync --group verifier`). From the repository root, with the output beside the clone:

```bash
uv run python code/verifier/readings/reproduce.py fresh_worlds --out ../verifier_runs --settings base --compare sources/verifier_fresh_worlds.json
uv run python code/verifier/readings/reproduce.py fresh_worlds --out ../verifier_runs --compare sources/verifier_fresh_worlds.json
uv run python code/verifier/readings/reproduce.py contrast_rule --out ../verifier_runs --compare sources/verifier_contrast_rule_from_key.json
uv run python code/verifier/readings/reproduce.py limits --out ../verifier_runs --compare sources/verifier_limits_from_key.json
```

| Reading | Settings (40 worlds each) | Rules and groupings | CPU minutes, one worker |
|---|---|---|---|
| `fresh_worlds` | `base`, the two artifact slopes, the artifact in one or in five batches | the rule on all groupings, on the decoy grouping alone and on a random grouping with the batch sizes | 11 for `base`, 48 for all five |
| `contrast_rule` | `base` (also read as `seven_groupings`), `artifact_between_batches`, `true_effects_vary_by_a_half`, `true_effects_vary_strongly` | `rule`, `rule_or_within_level`, `contrast_rule` and `rule_or_contrast` on all groupings, on the batch column alone, on the decoy and on the random grouping | 21 |
| `limits` | all but `seven_groupings`, which reads the base rows | `rule` and `rule_or_within_level` on the same groupings; for `seven_groupings` also batch with the added decoys, with the nested and with the crossed column, two columns alone, and what the correction over columns costs | 40 |
| `domain_evidence` | `seven_groupings`, `seven_groupings_artifact_between_batches`, `true_effects_vary_along_a_substantive_column` (next section) | `rule`, `contrast_rule` and `rule_or_contrast` over the eight selections of grouping columns under the six evidence conditions | 49: 47 for the 120 worlds, 2 for the readout |

Each reading builds its worlds from the seeds of the published reading, writes one `rows.json` per world under `<out>/<reading>/<setting>/`, `<setting>` being the internal name the code keeps for the setting (a world that has one is not run again), and reads them out with 10,000 bootstrap draws over worlds into `<out>/<published file name>`: per setting, rule and grouping, the share of artifact findings refuted, of true findings kept and the area under the curve, each with a 95% interval. It prints the file written with its time and CPU minutes; with `--compare`, the count of numbers compared and the paths of any that differ (exit 1). `--settings` takes setting names, `--workers` parallel worlds.

## Domain evidence

A domain step (`model_step/domain_step.py`) lets the verifier's model choose the grouping columns the rule tests. It reads the names of the table's grouping columns, a description of the study and of the columns when one is given, and, per column, the number of levels and the rows of the smallest and of the largest level; it never sees a finding, an effect, the answer key or a rule's result. Per column it writes a label, `processing` (a unit of how the data were produced or measured), `substantive` (a property of the units studied) or `unknown`, and whether the column is `noted` (the texts state that the conditions of measurement changed between its levels). It is asked twice, with the columns in the given order and reversed; an answer that is not valid JSON with every column once gets one repair turn naming the problem. A column keeps a label only when both answers give it (`unknown` otherwise) and is noted only when both note it. On a table of your own, with `code/verifier/model_step` on the path:

```python
import domain_step
from harness import client

llm = client.LLM(budget_usd=0.40, ledger_path="ledger.jsonl", cache_dir="cache")
columns = ["lot", "site"]
out = domain_step.label_columns(llm, objective=STUDY, guide=TABLE_GUIDE, table="plots.tsv", rows=len(df),
                                columns=columns, summaries={c: domain_step.level_summary(df, c) for c in columns})
```

`objective` describes the study and `guide` the table and its columns (each clipped to a few thousand characters); `level_summary` gives a column's number of levels and the rows of its smallest and largest level from a pandas DataFrame. `out["roles"]` holds each column's label and `out["stated"]` whether it is noted: true only when both answers say that the texts state that the conditions of measurement or of data production differed between the column's levels, a reading of the texts and not of what is likely in the field. `out["agree"]` says whether the two answers gave the same label, and `out["answers"]` holds both answers with their calls. The client needs an endpoint as the model step does (`VERIFIER_ENDPOINT`, next section); temperature 0, JSON mode, answers cached by request.

The worlds (`planted_worlds/seven_groupings.py`) carry seven grouping columns: the batch column (6 levels), a column nested in it (24), a crossed column (4) and four uninformative columns (3, 5, 10 and 20 levels). The settings are `seven_groupings`, the same with the artifact between batches, and `true_effects_vary_along_a_substantive_column`, where in level l of the crossed column each true main effect's slope is 0.24 (1 + 0.5 z_l), z_l the normal scores of four levels. `planted_worlds/descriptions.py` draws per world the columns' names, descriptions and notes from `description_vocabularies.py` and the planted role of each column (batch and nested processing, crossed substantive, each uninformative column one or the other), and writes the texts of the evidence conditions:

| Evidence | What the step reads besides the level counts |
|---|---|
| `names_hidden` | the names `col_1` to `col_7`, no text |
| `column_names` | the columns' names, no text |
| `column_descriptions` | the names, a paragraph on the study and one sentence per column |
| `descriptions_and_note` | the same and a note that the conditions of measurement changed between the levels of the batch column |
| `descriptions_and_wrong_note` | the same with the note on an uninformative column presented as processing |

Under `no_evidence` there is no step. The selections (`rule/selections.py`) are decided from the stored results per column; nothing is run again. Over the usable columns U of a selection, m = |U| and α = 0.01, the rule refutes when min over U of min(1, c_s p_Q,s) < α, and the contrast rule when some column has z_crude ≥ 1.96, min(1, c_s (1 − Φ(z_d,s))) ≤ α and z_within < 1.96; c_s = m unless said otherwise:

- `every_column`: the seven columns.
- `processing_columns`: the columns labelled processing; all seven when none is.
- `noted_columns`: the noted ones among the processing columns; the processing columns when none is noted.
- `processing_columns_weighted_to_noted`: the processing columns with c_s = 2 m₁ on the m₁ usable noted ones and 2 m₂ on the m₂ others (half of α to each part); c_s = m when m₁ or m₂ is 0; all seven when no column is labelled processing.
- `batch_alone`: the batch column. `planted_processing_columns`: the columns whose planted role is processing.
- `random_columns_as_many_as_processing`, `random_columns_as_many_as_noted`: a finding's mean decision with c_s = m over all C(7, k) sets of k columns, k the size of the processing or of the noted selection.

```bash
uv run python code/verifier/readings/reproduce.py domain_evidence --out ../verifier_runs --workers 2 --compare sources/verifier_domain_evidence_planted_worlds.json
uv run python code/verifier/model_step/domain_step_on_worlds.py labels --out ../verifier_runs/domain_step --cap 0.40
```

The first decides every finding of the 120 worlds from its claim in the answer key over every grouping column, the contrast statistic included (`readings/domain_evidence_from_key.py`), reads the step's labels from `sources/verifier_domain_evidence_planted_worlds_labels.json` and writes, per setting, evidence condition, selection and rule, the shares refuted and kept with the paired differences, the step against the planted roles and the recomputation (`readings/domain_evidence_readout.py`); no model is called. The second asks the domain step on the 40 worlds under the five conditions with a step (`--cap` is the client's spending limit; it needs `VERIFIER_ENDPOINT`) and writes one record per world and condition with the labels under the code's column names; `--labels ../verifier_runs/domain_step` then reads the first from those labels instead of the released ones.

## The model step

`model_step/write_effect.py` gives the model the world's public files and one finding's text and lets it run Python on the data in a sandbox until it submits a module that defines `CLAIM` and `effect(df)`. The host reads the module's syntax tree and refuses one that could reach the rule or the result; a driver then runs the gate and the rule on the module in the sandbox, and the verdict comes from the driver's result file. It needs an OpenAI-compatible chat completions endpoint (`VERIFIER_ENDPOINT`, `VERIFIER_MODEL`, `VERIFIER_API_KEY`; the published runs used DeepSeek-V4-Flash at temperature 0) and Linux namespaces for the sandbox: as root, the script runs as an unprivileged user in new mount, network and process namespaces; otherwise in a user namespace; where neither works it stops unless `VERIFIER_ALLOW_NO_ISOLATION=1`. `harness/config.py` lists every setting.

```bash
uv run python code/verifier/model_step/write_effect.py prepare --seeds FIRST-LAST --settings base
uv run python code/verifier/model_step/write_effect.py findings --seed SEED --setting base --out ../verifier_runs/model_step finding.txt
```

`prepare` writes the public files of worlds whose seeds run from `FIRST` to `LAST`; `findings` decides each text file, one finding's text each, on the world of `SEED`, prints its status and verdicts, and writes a record per finding.

## Tests

`tests/test_verifier_code.py` (about 12 seconds with the verifier group, skipped without it): the rule refutes the artifact and keeps a true finding on a small world, the contrast rule refutes an artifact between batches that the rule keeps, the bootstrap is deterministic, Cochran's Q and the decision equal a hand-computed case, every setting has a published name, the screen refuses a module that could reach the rule, the model step runs with a stand-in for the model, the selections and the weighted decision equal hand-written cases, the labels file gives the published table of the domain step, the descriptions show no forbidden word, and with a stand-in for the model the domain step asks both orders, repairs an incomplete answer and merges the two, and its driver keeps a planted world's labels under the code's column names. With `VERIFIER_SLOW=1` two more tests reproduce the base fresh worlds and the domain-evidence reading against their published files.

## Files

| Path | Content |
|---|---|
| `rule/refute_rule.py` | The groupings of a table, the per-level effects and bootstrap, Cochran's Q, the decision and the gate. |
| `rule/estimators.py` | The effect estimators of the claims and of the scripted runs, and Cochran's Q. |
| `rule/within_level.py` | The rule and `rule_or_within_level`, decided from stored grouping results. |
| `rule/contrast.py`, `rule/contrast_rule.py` | The contrast statistic, and the contrast rule with `rule_or_contrast`. |
| `rule/selections.py` | The selections of grouping columns from the domain step's labels, and the decisions over a selection with weighted Bonferroni. |
| `planted_worlds/generator/` | The generator: mechanisms, vocabularies, task files, the answer key and the map from claims to the planted truth. |
| `planted_worlds/` | Worlds and settings, the answer key's roles and classes (`truth.py`), the scripted runs, the decoy and random groupings. |
| `planted_worlds/seven_groupings.py`, `descriptions.py`, `description_vocabularies.py` | The worlds of the domain-evidence reading, and the names, descriptions and notes of their columns under each evidence condition. |
| `readings/` | The four readings, their readouts, `reproduce.py`, `domain_labels.py`, which reads the domain step's labels, and `names.py`, which maps the names the code keeps to the published ones. |
| `model_step/write_effect.py` | The model step, its prompt, screen and driver. |
| `model_step/domain_step.py`, `domain_step_on_worlds.py` | The domain step (prompt, two orders, repair turn, parser, merge), and its run on the worlds of the domain-evidence reading. |
| `model_step/harness/` | The chat client with a budget cap, the tool loop, the sandbox and the public view of a task. |

## This code and the runs

No benchmark task, agent run or model reply is here. The runs used this code under earlier names. Here the modules and settings have plain names, comments and docstrings say what the code does, and code that served only other work is removed. The code keeps a name as it ran wherever the name keys a random stream or a hash: setting and grouping names inside the code, and the salts, which carry one-line comments; renaming them would change every random draw and so every published number. `readings/names.py` gives the published words when a result is written.

How this was checked:

- Each Python file, as a syntax tree without comments and docstrings and with the names mapped, equals the file that ran, apart from removed code, the rule names and the labels the code writes into its outputs, the command lines of the two model steps, the sandbox's mount points, and the harness's settings, now read from environment variables.
- The domain step's prompt texts are those that ran, and their hash with the run's own version label and order names equals the one the run recorded.
- `readings/names.py`, `readings/reproduce.py` and `readings/domain_labels.py` are new.
- Run with this folder's code, the four readings above reproduce their published files number for number (2,119 numbers, and 8,289 for `domain_evidence` from the released labels). No model was called with this folder's code.

# Third-party notices

Project-owned code, text and data in this repository are licensed under [Apache-2.0](LICENSE). The files below derive
from other projects or from published data and keep the terms their sources state. Nothing else is included from
elsewhere: the Python packages named in `pyproject.toml` and `uv.lock` are installed under their own licenses and are
not part of this repository, and neither OpenScience, the agent of every system compared here, nor any task of
TruthInsightBench is included.

| Files here | Source | Terms, as the source states them |
|---|---|---|
| `code/adapter/openscience_baseline.py`, `code/adapter/openscience_protocol.py`, `code/adapter/openscience_final.py` | TruthInsightBench, `agents/adapters/openscience.py` | Apache-2.0 |
| `code/kit/evkit/report_check.py`, `code/kit/evkit_records/report_check.py`: the finding headings | TruthInsightBench, `agents/validate_output.py` | Apache-2.0 |
| `code/kit/evkit/test_evkit.py`, `code/kit/evkit_records/test_evkit.py`: the patterns of the record checks | TruthInsightBench, `evaluation/evaluator/finalize_scores.mjs` | Apache-2.0 |
| `examples/dev_run_earthscience_01/` | the data of TruthInsightBench's task `EarthScience_01_glacial_fluvial_erosion`, from Wilner et al. (2024) and its data record | CC BY 4.0 |
| `scripts/fonts/CMUSerif-Roman.ttf`, `CMUSerif-Bold.ttf`, `CMUSerif-Italic.ttf`, `CMUSerif-BoldItalic.ttf` | Computer Modern Unicode fonts | SIL Open Font License, Version 1.1 |
| `code/readouts/confirmation_scores.py`: the per-task scores of Claude Code | the TruthInsightBench paper, as published | cited |
| `sources/verifier_second_benchmark.json`: aggregates only | the data of DiscoveryBench (its real part) and BLADE | Open Data Commons Attribution License (ODC-By) 1.0 |
| `sources/verifier_other_laboratories.json`: aggregates only | the data of 13 multisite replication projects (Many Labs 1 to 4, attentional SNARC, ManyBabies 1, 1 bilingual and 3, the Psychological Science Accelerator's COVID-19 rapid-response and accelerated CREP projects, Many Smiles, ManyDogs 1, ManyClasses 2) | each project's own terms, listed below: CC0 1.0, CC BY 4.0, MIT, or GPL-3.0 (Many Labs 2, analysis only) |
| `sources/verifier_library_and_search_before_the_run.json`: aggregates only | the data of the multisite replication projects of `sources/verifier_other_laboratories.json`; no work, text or row of the literature or of the data on related questions given to the agent | each project's own terms, listed below |
| `sources/verifier_gate_against_withheld_laboratories.json`: aggregates only | the data of the multisite replication projects of `sources/verifier_other_laboratories.json`; no advice, report or row of any project | each project's own terms, listed below |

## TruthInsightBench

- Upstream: <https://github.com/TruthInsight-stack/TruthInsightBench>
- License: Apache-2.0. The repository's `LICENSE` is the Apache License, Version 2.0, and its README states that
  TruthInsightBench-authored software, documentation, benchmark metadata and evaluation assets are licensed under
  Apache-2.0. The files used here carry no copyright header upstream, and the repository has no `NOTICE` file.
- Paper: TruthInsightBench: An Evidence-Grounded Benchmark for Automated Evaluation of Open-Ended Scientific Discovery
  Agents, <https://arxiv.org/abs/2609.05079>.

Changes, stated as section 4 of the Apache License asks:

- `code/adapter/openscience_baseline.py` is the benchmark's OpenScience adapter with one setting added: it writes the
  model's context and output limits into OpenScience's global config from `OS_CONTEXT_LIMIT` and `OS_OUTPUT_LIMIT`.
- `code/adapter/openscience_protocol.py` and `code/adapter/openscience_final.py` are built on that adapter. They add the
  protocol's turns (the split turn, the discovery turn, the self-review turn, the referee and the revision turn), the
  protocol text in the system prompt, the kit on the agent's `PYTHONPATH`, the split guard plugin, the report check
  after each turn and the same context limits; `openscience_final.py` uses the kit that writes the records line. All
  three import `common.py` from the benchmark's `agents/adapters/`, which is not included.
- `report_check.py` in each kit folder copies the finding headings of `agents/validate_output.py` and cuts a report
  into finding sections as `evaluation/evaluator/score_cohort.mjs` does, written again in Python;
  `test_report_check.py` compares the copied headings with the benchmark's file when `TIB_DIR` names a checkout.
- `test_evkit.py` in each kit folder copies the patterns that `evaluation/evaluator/finalize_scores.mjs` applies to a
  run's records.
- `examples/dev_run_earthscience_01/run_receipt.json` and `submission_validation.json` were written by the benchmark's
  runner and validator during the run.

## The data of the example run

- Task: TruthInsightBench's development task `EarthScience_01_glacial_fluvial_erosion`.
- Source study: Joel A. Wilner, Bailey J Nordin, Alexander Getraer, Rowan M. Gregoire, Mansa Krishna, Jiawen Li,
  Derek J. Pickell, Emma R. Rogers, Kalin T. McDannell, Marisa C. Palucis and C. Keller. Limits to timescale dependence
  in erosion rates: Quantifying glacial and fluvial erosion across timescales. Science Advances, 2024.
  <https://doi.org/10.1126/sciadv.adr2009>
- Data and code record: <https://doi.org/10.5281/zenodo.13944782>
- License: CC BY 4.0 (<https://creativecommons.org/licenses/by/4.0/>), as TruthInsightBench's
  `provenance/THIRD_PARTY_NOTICES.md` and `provenance/source_attribution.json` record it for the article and the data
  record.

TruthInsightBench selected and, depending on the task, renamed, reshaped, normalized or converted the files it took
from each source. The task's data files are not included here. The files under `examples/dev_run_earthscience_01/`
(tables, figures, code and text written by the agent, the referee and the kit) are computed from TruthInsightBench's
copy of that data. The study's authors have not reviewed or endorsed them.

## Fonts

- Files: `scripts/fonts/CMUSerif-Roman.ttf`, `CMUSerif-Bold.ttf`, `CMUSerif-Italic.ttf`, `CMUSerif-BoldItalic.ttf`.
- Source: the Computer Modern Unicode fonts, Copyright (C) 2003-2009 Andrey V. Panov, with Reserved Font Family Name
  "Computer Modern Unicode fonts", made from the METAFONT fonts of Donald E. Knuth and the other authors that
  `scripts/fonts/OFL.txt` names.
- The four files are the unmodified files `cmu-serif-500-roman.ttf`, `cmu-serif-700-roman.ttf`,
  `cmu-serif-500-italic.ttf` and `cmu-serif-700-italic.ttf` of the npm package `computer-modern` 0.1.3, renamed.
- License: SIL Open Font License, Version 1.1. Its full text and the copyright notices are in `scripts/fonts/OFL.txt`,
  next to the fonts.

## Published results

`code/readouts/confirmation_scores.py` carries the per-task scores of Claude Code that the TruthInsightBench paper
publishes, for the comparison with the paper; the front page's figures for the paper's best system come from the same
paper. They are the paper's numbers, cited from it.

## DiscoveryBench and BLADE

- DiscoveryBench: <https://huggingface.co/datasets/allenai/discoverybench> (its real part) and
  <https://github.com/allenai/discoverybench>; paper: DiscoveryBench: Towards Data-Driven Discovery with Large
  Language Models, <https://arxiv.org/abs/2407.01725>. License: Open Data Commons Attribution License (ODC-By) 1.0, as
  its dataset card and repository state it.
- BLADE: <https://github.com/behavioral-data/BLADE> (the data sets of the package `blade-bench` 0.1.1); paper: BLADE:
  Benchmarking Language Model Agents for Data-Driven Science, <https://arxiv.org/abs/2408.09667>. License: data
  Open Data Commons Attribution License (ODC-By) 1.0 and code Apache-2.0, as its README and
  `blade_bench/datasets/LICENSE` state them.

Finding 51 plants variables in the tables of both benchmarks. No table, column, question or answer of either is
included: `sources/verifier_second_benchmark.json` holds only aggregates computed on their tables (shares of claims
refuted, counts of tables, columns and claims). The tables come from the studies the benchmarks name, under their
benchmark's terms; their authors have not reviewed or endorsed these numbers.

## Multisite replication projects

Finding 53 reads the verifier's tests on tables built from the public data of these projects, each under the terms it states:

- Many Labs 1: <https://github.com/ManyLabsOpenScience/ManyLabs1>. License: CC0 1.0.
- The Registered Replication Report on attentional SNARC: <https://github.com/ljcolling/attentional_snarc>. License:
  MIT.
- ManyBabies 1: <https://github.com/manybabies/mb1-analysis-public>. License: MIT.
- ManyBabies 1 bilingual: <https://github.com/manybabies/mb1b-analysis-public>. License: MIT.
- ManyBabies 3: <https://github.com/manybabies/mb3-analysis-public>. License: MIT.
- Many Labs 2: <https://github.com/ManyLabsOpenScience/ManyLabs2>. License: GPL-3.0, as the repository states it (the
  project's OSF records state CC0 1.0). Its data were used for analysis only; only aggregates computed on them are
  released here.
- Many Labs 3: <https://osf.io/ct89g/>. License: CC BY 4.0.
- The Psychological Science Accelerator's COVID-19 rapid-response project: <https://osf.io/3g7vq/>. License: CC0 1.0
  for the project and its study components, CC BY 4.0 for its shared data component.
- Many Labs 4: <https://osf.io/8ccnw/>. License: CC0 1.0.
- The Many Smiles Collaboration: <https://osf.io/ac3t2/>. License: CC0 1.0.
- ManyDogs 1: <https://osf.io/9r5xf/>. License: CC BY 4.0.
- The Psychological Science Accelerator's accelerated CREP project (PSA004): <https://osf.io/erm92/>. License: CC BY
  4.0.
- ManyClasses 2: <https://osf.io/t5ma3/>. License: CC BY 4.0.

No row, laboratory, participant, item or text of any project is included: `sources/verifier_other_laboratories.json`
holds only aggregates computed on their tables (shares of items, differences, counts of tables, laboratories and rows).
The data belong to the projects and their laboratories; their authors have not reviewed or endorsed these numbers.

## The benchmark's tasks

The readouts in `sources/` and the files in `data/` hold numbers computed on the benchmark's tasks and on runs over
them. Each task's source study, data record and license are listed in TruthInsightBench's
`provenance/THIRD_PARTY_NOTICES.md`; TruthInsightBench states there that scientific data and other third-party material
keep their upstream terms.

If you hold rights in any of this material and find it misattributed, please open an issue, and the attribution will be
corrected or the material removed.

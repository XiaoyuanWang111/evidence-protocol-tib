<div align="center">

<h1>Evidence Protocol for Science Agents</h1>

<p><strong>A protocol that raises a science agent's benchmark score by 19 points, to 18.5 above the TIB paper's best system, without raising either measure of truth, and a verifier across runs measured against planted truth</strong></p>

<p>
  <a href="https://github.com/TruthInsight-stack/TruthInsightBench"><img src="https://img.shields.io/badge/Built_on-TruthInsightBench-258D88" alt="Built on TruthInsightBench"/></a>
  <img src="https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white" alt="Python 3.12 or newer"/>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-2563EB" alt="License: Apache-2.0"/></a>
</p>

</div>

## 🔬 TL;DR

**An *evidence protocol*, which makes a science agent validate each finding on data it set aside, raises its score on [TruthInsightBench](https://arxiv.org/abs/2609.05079) (TIB) by 19.38 points, from 59.84 to 79.22 on the 32 held-out tasks, 18.5 above the TIB paper's best system, and neither measure of truth rises with it:** the *hidden target*, the score's part for matching two hidden findings (*cards*) of the source study, moves by −0.98 [−2.03, +0.12], and *sealed truth*, a test of claims on data sealed before the run, moves by −0.015 [−0.104, +0.067]† in a registered test of an earlier version. Several runs together hold more of the hidden target than one, but nothing tried reliably picks it out.

![Summary of effects](figures/fig0_summary.png)

**The score rises; the two measures of truth do not.** Effects with 95% intervals; sealed truth† is the earlier version's, development judge; the dashed line marks the registered prediction, an effect below 0.15, which held.

**A *verifier across runs* tests each proposed finding on the data.** On *planted worlds*, tables with known causes (an *answer key*), it refuted 0.425 of the *artifacts* agent runs reported, associations present in some batches only, and kept 0.987 of their true findings; a random-row hold-out refuted 0.075. On 837 findings of 14 held-out tasks it refutes 0.714 of those it decides, against 0.095 on random groupings of equal level sizes; most of these refutations say that an effect is not one size (finding 42). Shown the verifier's verdicts on its draft, the agent writes 0.133 [0.017, 0.250] fewer artifact findings per final report than a second session without them, with no loss of true findings (finding 36); on the benchmark's own tables with planted truth, artifact findings stated with no limit fall with the verdicts (−0.283 [−0.509, −0.116]; finding 39), and they still fall where the test cannot reach the artifacts (−0.233 [−0.400, −0.100]; finding 43). Against a part of each benchmark table sealed before the run, the findings the rule refuted held there more often than those it kept, a check of replication, not truth (0.335 [0.166, 0.483]; finding 44). As the gate of a loop that revised the agent's advice, the verifier accepted 1 of 9 proposals, and on fresh worlds the advice accepted last is not shown to write fewer artifact findings than the agent without advice (finding 41). Every reading is in [`docs/results.md`](docs/results.md).

**Terms.**
- *Earlier version*: the protocol version that findings 7 and 8 test.
- *Artifact between batches*: made by differences between batches; those above are *inside batches*.
- *Random twin*: a random grouping with a column's level sizes.
- *Processing* column: part of how the data were made (a batch); *substantive*: a property of the units.
- † Reported from the experiment's log; no readout in this repository.

## 🎯 Five questions

| Question | What was done | Result |
|---|---|---|
| Does evidence found before the agent decides make its findings better? | The agent's own validation on OpenScience 2.0.1 (data set aside, a locked rule, a referee); a domain step's guidance from the study's description, given before the agent analyses planted worlds; the verifier's verdicts on its draft, shown before its final report. | Own validation: run score **+19.38**; hidden target −0.98 [−2.03, +0.12]; sealed truth −0.015 [−0.104, +0.067]† (earlier version, development judge): better records, no sign of more correct findings. Guidance: no fall shown in artifact findings per run (−0.075 [−0.300, 0.150]), and no loss of true findings beyond the registered bound (finding 34). Verdicts: 0.133 [0.017, 0.250] fewer artifact findings per final report than a second session without them, and no loss of true findings (0.117 [0.017, 0.217]; finding 36); on the benchmark's own tables with planted truth, 0.283 [0.116, 0.509] fewer stated with no limit (finding 39), and 0.233 [0.100, 0.400] fewer where the test cannot reach the artifacts, so a fall after the verdicts is not evidence that the test found them (finding 43). |
| Does it beat the current best systems? | Held-out tasks, official judge. | Yes in run score: **79.22** and **82.47** at a larger context limit against **60.68** for the TIB paper's best system, with our baseline at 59.84 against the paper's 59.45 for the same agent. At the paper's own context limits the protocol's **76.05** is above it too, and our baseline's 51.98 is below the paper's 59.45 (finding 57). Most of the gain is in code-checked records (one test). |
| Can a domain's evidence be brought in at inference time? | Abstracts for the selector and for the agent; column names for the verifier. | Abstracts did not help the selector (−0.56 [−1.29, +0.16], development judge) and, given to the agent before it analyses, are not shown to change its findings per report that hold on a sealed part (0.000 [−0.250, 0.188]; finding 48). Columns chosen from their names keep 0.965 of true effects that vary with a unit property, against 0.437 for every column (claims from the answer key). On the benchmark's tables readers with the article accept 2 of the 8 columns chosen there (finding 37). |
| Does the system improve itself as it is used? | Three loops with registered predictions. | Not shown: gates accepted the changes a model proposed to the protocol when they raised the judge's score, sealed truth or a mix; 17 of 19† distinct proposals rewrote one step, and no final version raised its gate's signal†. With the verifier as the gate, on planted worlds, a third loop accepted 1 of 9 proposals, and the advice accepted last is not shown to write fewer artifact findings than the agent without advice (finding 41). |
| Is there a new form of verification? | A verifier across runs. | On planted worlds it refutes 0.425 of artifact findings and keeps 0.987 of true ones. With truth planted in the benchmark's tables it refutes 0.010 of true effects that are the same everywhere and 0.809 of varying ones: a refutation need not be an error. |

## 🧭 Method

![One protocol run in six steps](figures/fig8_method.png)

| System | What it is |
|---|---|
| **Baseline** | OpenScience 2.0.1 with DeepSeek-V4-Flash through the benchmark's adapter, at the other systems' context limits. |
| **Protocol** | Adds the protocol text, the phases above and the kit (`evkit.py`), which records each step and judges no claim. |
| **Final system** | Adds a **records line** per finding citing the code, result and replication file that validated it ([example](examples/dev_run_earthscience_01/README.md)). |

**Benchmark.** TIB has 8 development and 32 held-out tasks; run score (0 to 100) = quality (0 to 80) + hidden target + yield − penalty, the last three 0 to 10. The official judge is GLM-5.1; tests under the development judge (DeepSeek-V4-Flash) or Claude Sonnet 5.5 say so. The development and Claude judges gave the prior-art rubric item only to findings matched to a card, so their quality scores partly read the cards.

## 🚀 Quick Start

Run the checks:

```bash
git clone https://github.com/XiaoyuanWang111/evidence-protocol-tib.git
cd evidence-protocol-tib
uv sync --group dev
uv run pytest
```

Rebuild the data files (byte-identical) and the figures:

```bash
uv run python scripts/build_data.py
for script in scripts/make_fig*.py; do uv run python "$script"; done
```

Reproduce one verifier reading without a model (about 11 CPU minutes; [`code/verifier/README.md`](code/verifier/README.md) has the others):

```bash
uv sync --group verifier
uv run python code/verifier/readings/reproduce.py fresh_worlds --out ../verifier_runs --settings base --compare sources/verifier_fresh_worlds.json
```

[`code/README.md`](code/README.md#running-one-task) says how to run a system on one task.

## 📁 Repository

```text
evidence-protocol-tib/
├── docs/results.md            lines of work, the 57 findings, cost tables, limits
├── docs/what_did_not_work.md  every test that missed, and why
├── figures/                   figures and CAPTIONS.md
├── data/                      figure data; predictions.csv, predictions_verifier.csv
├── sources/                   readouts every number is built from; the domain step's labels
├── scripts/                   build_data.py, make_fig*.py, run_readouts/
├── code/                      kit, protocol text, adapters, referee, runner, readouts, verifier/
├── examples/                  one run of the final system
└── tests/                     checks that pages, data and code agree with the readouts
```

The tasks, runs and model replies are not included, except the run in `examples/`. Held-out tasks appear only as aggregates, except one readout with the paper's published per-task scores of Claude Code; it holds no value of ours.

## 📊 Results

Results are on the held-out tasks under the official judge unless marked; [`docs/results.md`](docs/results.md) has the 57 findings. Of the 102 predictions in the record, 64 held, 33 did not hold and 5 could not be read; the verifier's tests registered 1,241 predictions, of which 1,135 held, 92 did not hold and 14 could not be evaluated.

**Table 1. Run score by system.** Paired differences, 95% intervals over tasks; for the copies, standard errors over runs.

| System | Runs | Run score | Compared with | Run-score difference | Hidden-target difference |
|---|---|---|---|---|---|
| Paper's best: Claude Code (paper, 32 tasks) | | 60.68 | | | |
| Baseline | 32 | 59.84 | | | |
| Protocol, two seeds | 64 | 79.22 | baseline | +19.38 [+16.97, +21.88] | −0.98 [−2.03, +0.12] |
| Protocol, third seed | 32 | 79.60 | the two seeds | +0.39 [−1.74, +2.35] | |
| Final system, real runs | 32 | 82.47 | protocol, third seed | +2.87 [−0.11, +6.02] | +0.08 [−1.09, +1.17] |
| Protocol copies, line added | 64 (53 with a line) | 84.28 | their originals | +5.07 (SE 0.72) | +0.08 (SE 0.25) |

### The score

The protocol scores **19.38** points above the baseline and **18.5** above the paper's best system; the registered predictions held, though they were registered after other judges had scored the same runs. Under five judges the difference is positive, from +15.5 to +24.9. At the paper's own context limits the difference is +24.07 [+21.69, +26.46] and the protocol, at 76.05, is above the paper's best system; our baseline there scored 51.98, 7.47 below the paper's own run of it (finding 57).

### What the score rewards

In a registered two-by-two test of the earlier version (development judge), the only one that splits the gain by item, the protocol added 8.78 points [+6.98, +10.49]†: **+8.27**† on record items checked by code, in the format the kit writes, and +3.21† on the items the judge scores (the parts overlap). Its effect on sealed truth was **−0.015** [−0.104, +0.067]†; the registered prediction, an effect below 0.15, held under three versions of the measure†.

![Score parts and sealed truth](figures/fig7_score_and_truth.png)

**Most of the protocol's points come from records checked by code; sealed truth does not move.** Top: the score and parts of it; bottom: sealed truth.

A records line that only cites the records raised copies of finished runs by **5.07** points (4.69 after the judge's drift); in real runs its +2.87 is not confirmed.

### Cost

A protocol run makes about seven times the model calls of a baseline run; at about equal prompt tokens the best of seven baseline runs scored **11.84** points [+9.29, +14.50] below one protocol run without the prior-art item, and 11.37 as scored (Sonnet judge).

### Choosing among runs

Under the official judge one protocol run, averaged over its three seeds, reaches 5.76 of 10 on the hidden target; the best level of each card over three runs, an oracle, gains **+1.98**. Nothing that reads the findings' text chooses reliably, abstracts of earlier works included (−0.56 [−1.29, +0.16], development judge). The verifier's refutations do not choose either by an amount 14 tasks can show: the run it refutes least holds +0.24 [−0.39, +0.83] more than a run at random, where the best run holds 1.73 more (finding 38). On planted worlds, against the answer key, the run that replication on new batches refutes least holds 0.144 [0.078, 0.215] fewer artifact findings per report than a run at random; for the rule and the designed test no difference from a run at random is shown (finding 40). Against a sealed part of each benchmark table, the run plain replication refutes least is not shown to beat a run at random (0.185 [−0.052, 0.481] in findings that hold minus findings that fail per report) and falls 0.676 [0.361, 1.033] short of the best run (finding 44).

### A verifier across runs

A model step (DeepSeek-V4-Flash) writes each finding's effect as code; the rule computes it in each level of every grouping column and refutes the finding when the levels differ more than chance allows (Cochran's Q, Bonferroni over the columns, level 0.01). Every test was registered; findings 25, 27, 29, 30, 33, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55 and 56 say what was added after related readings.

![Verifier steps](figures/fig13_verifier_method.png)

**One finding through the verifier.** Dashed: added steps. Grey: the control.

- **On planted worlds the test separates.** On 413 agent-run findings on 14 worlds it refuted 0.425 [0.235, 0.632] of the 40 artifacts and kept 0.987 [0.958, 1.000] of the 79 true findings. A random-row hold-out refuted 0.075 of the artifacts and 0.089 of the true findings; agreement between runs refuted 0.550 and 0.342. On random twins the rule refutes 0.076 and 0.139 of true findings (batch and nested-column sizes), above its level 0.01, so shares refuted are read against them.
- **Its three limits hold with the model step:** seven grouping columns cut the artifacts refuted from 0.561 to 0.295; it keeps 0.340 of true effects that vary strongly between batches; it refutes 0.011 of artifacts between batches (findings 23 to 25).
- **On the benchmark a refutation is the usual outcome:** the rule decides 0.309 [0.169, 0.461] of the 837 findings and refutes 0.714 [0.572, 0.792] of those, against 0.095 [0.040, 0.166] on random twins. With every level visible, 143 of the 185 refuted findings (0.773 [0.662, 0.861]) have the finding's sign in every level and are shown when the levels are pooled; in levels the rule did not see, the effect's size differs for 0.625 [0.535, 0.770] of the refuted and 0.298 [0.197, 0.371] of the kept, and no difference from random twins is shown in how often those levels show the finding (0.038 [−0.034, 0.186]; finding 42).
- **With truth planted in the benchmark's own tables the rule stays near its level and, with the contrast rule, finds most artifacts** (finding 35): it refutes 0.010 [0.005, 0.019] of 1,260 true effects that are the same everywhere (0.012 on random twins) and, over the column they were planted along, 0.784 [0.703, 0.862] of artifacts inside a column's levels (outcomes not concentrated in a few rows) and, as the contrast rule, 0.969 [0.954, 0.986] of artifacts between them; over every column it refutes 0.809 of true effects that vary along one. With the artifacts along a hidden grouping that keeps a recorded column's labels on half of its rows, the verifier refutes 0.245 [0.141, 0.331] of claims from the answer key on artifacts inside its levels and 0.140 [0.025, 0.242] on those between them, against 0.045 and 0.010 where it keeps none and 0.688 and 0.965 where it is the column, as expected by construction at these two ends (finding 45).
- **A contrast rule (effect on all rows above that inside a column's levels) refutes planted artifacts between batches** (0.933 of claims from the answer key; 11 of 13 from agent runs); on the benchmark its registered difference from random twins did not hold (findings 29 to 31).
- **On new batches of a planted world, plain replication refutes more artifacts than a test designed for each result:** designed minus replication −0.333 [−0.393, −0.277] on claims built from the answer key; on the table itself, designed minus the rule and the contrast rule together, −0.267 [−0.327, −0.210]; on findings of agent runs, designed on new batches minus the rule, 0.125 [−0.047, 0.295] (finding 40).
- **As a loop's gate, the verifier was read against truth once, on planted worlds whose artifact is the kind its test is made for** (finding 41): by chance alone, the gate accepts a proposal in a round of three with probability 0.028; over every pair, a proposal minus the current advice is 0.009 [−0.093, 0.111] artifact and 0.069 [−0.093, 0.231] true findings per report.
- Against a part of each benchmark table sealed before the run (18 tables of 12 held-out tasks, four runs of the baseline agent on each; finding 44), each finding and each result that several runs share was classed by whether its own statistic holds there. Of those plain replication on the unseen part refuted, 0.180 held, against 0.974 of those it kept (−0.794 [−0.889, −0.713]); replication on one part predicts replication on another drawn alike, so this is the yardstick, not a result. Of those the rule refuted on the visible part, 0.899 held, against 0.563 of those it kept (0.335 [0.166, 0.483]). For the designed test on the unseen part, 0.750 against 0.664, a difference is not shown (0.086 [−0.092, 0.258]); on copies of the tables with every column but the item's variables shuffled among the rows, where each refutation is a false alarm, it refutes 0.242 [0.151, 0.343], against 44 of 184 on the tables. Results that several runs share held more often than findings of one run that are in no shared result (0.227 [0.048, 0.385]), but on the sealed rows drawn at random alone this is not shown (0.172 [−0.033, 0.368]). On one development table, against rows that a later release of its compilation adds from other studies, findings and shared results held less often on a sample of those rows than on as many sealed rows drawn at random (−0.188 [−0.248, −0.130]), and the registered prediction that shared results hold there more often than findings of one run that are in no shared result did not hold (0.067 [−0.125, 0.247]; finding 46).

![Shares of findings refuted](figures/fig10_verifier_across_runs.png)

**Where the truth is known the test on data separates; on the benchmark it refutes most of what it can decide.** Shares refuted, 95% intervals; hollow: groupings that carry nothing; top: artifact and true findings, two rows per check.

### Domain evidence chooses what the verifier tests

A domain step labels each grouping column processing, substantive or unknown from its name, sometimes with a description of the study, and notes columns where measurement changed; it sees no finding. The rule tests the processing columns, its level split in half between the noted and the others. On claims built from the answer key all 54 registered predictions held (finding 32), the 8 primary ones on the descriptions and the note.

- **Over the columns labelled processing from their names alone, the rule keeps 0.965 of the true effects that vary with a property of the units;** descriptions of the study did not raise it (0.953).
- **For artifacts inside batches, a note that measurement changed between batches raises the share refuted from 0.553 to 0.689,** below the batch column's 0.788, which testing only the noted column reaches; a note on a wrong column gives 0.553.
- **On the benchmark's own tables the rule refutes more over both kinds of column than over random twins.** It refutes 0.092 [0.018, 0.191] of all findings more over processing columns and 0.127 [0.031, 0.239] over substantive ones; the registered primary prediction of a larger excess over substantive ones did not hold (−0.035 [−0.145, 0.066]). No prediction's status changes on a second run of the model step. With no truth label, neither excess is an error rate (finding 33).
- **With truth planted in those tables, the labels decide what the rule finds:** over the processing columns alone it refutes 0.750 of artifacts planted along a processing column and 0.092 of artifacts and 0.077 of varying true effects along a substantive one (130 claims, 4 tasks, no registered bound).
- **Readers with each study's article reject most of the step's processing labels on those tables:** of the 8 columns it labels processing on 10 held-out tasks, two readers (sessions of Claude Opus 5.5) label 2 processing and 5 substantive; the registered bound of 0.56 did not hold (finding 37).

![Columns a domain step chose](figures/fig12_domain_evidence.png)

**Columns chosen from a domain step's labels, on claims built from the answer key.** Rows: what the step reads; columns: processing columns, noted ones, processing columns weighted to the noted. Shares with 95% intervals: artifacts inside batches refuted (top), varying true effects kept (middle), artifacts between batches refuted by the contrast rule (bottom). Hollow: random columns as many; dashed: every column; dotted: the batch column.

### Domain evidence before the agent decides

On 40 planted worlds the agent ran on the table alone, with the study's description, and with guidance added. The guidance, from the domain step, asks that associations be tested inside the levels of processing columns. The primary prediction of fewer artifact findings failed, that on true findings held: against the table alone the guidance changed artifact findings per run by −0.075 [−0.300, 0.150] and true findings by 0.100 [−0.150, 0.325]. Of the artifact findings, 8 of 22 on the table alone and 13 of 19 with the guidance warn of the artifact in their own text. After the run the verifier let 6 of the 22 and 11 of the 19 reach a reader; 4 and 3 of these carry no such warning. Any gain is an upper bound: the description's authors planted the artifact (finding 34).

On the benchmark's own tables the agent also ran 4 times per table with and 4 times without a file of 12 abstracts of earlier works, from one search on the title of its research objective, and a request to read it first and to compare its findings with it. The file was read in all 72 runs that had it; the agent's own literature search, which could not reach its services from the runs, returned no work. Findings per report that hold on a sealed part changed by 0.000 [−0.250, 0.188], within the registered bound on harm (−0.3), and those matched to a hidden card by the development judge by 0.167 [−0.028, 0.338]: the registered gain, a lower end above 0, did not hold (finding 48).

### The verifier's verdicts before the final report

On 60 planted worlds two second sessions turned the agent's draft into a final report, one shown the verifier's verdict on each finding. Per report, artifact and true findings: draft 0.500 and 0.833; second session without the verdicts 0.467 and 0.700, with them 0.333 and 0.817; draft with refuted findings removed 0.250 and 0.800. Both registered tests held: with the verdicts minus without, −0.133 [−0.250, −0.017] artifact findings and 0.117 [0.017, 0.217] true findings per report. Of 32 refuted draft findings, 20 were no longer stated with the verdicts, 5 without. The artifact is the kind the verifier's test is made for (finding 36).

On the benchmark's own tables, 60 worlds of 14 held-out tasks each carry five added variables of known relation, and two readers read each report. Per report, artifact findings with no limit and true findings: draft 0.600 and 1.917; second session without the verdicts 0.467 and 1.900, with them 0.183 and 1.950. Both registered tests held: with minus without, −0.283 [−0.509, −0.116] and 0.050 [0.000, 0.095]. Of 28 refuted draft findings on the true effect that varies, 28 carried a limit with the verdicts, 9 without. The artifacts lie along columns the verifier tests (finding 39). With the artifacts along a grouping that no column records, which the test cannot reach: second session without the verdicts 1.433 and 1.950, with them 1.200 and 1.950; with minus without, −0.233 [−0.400, −0.100] and 0.000 [−0.050, 0.050] (finding 43). Of the 173 times a draft finding names an artifact, the verifier kept 57, refuted 10 and could not test 106; the fall is in the 116 it refuted or could not test (67 with no limit with the verdicts, 86 without), not in the 57 it kept. On the slope in place of the statistic a finding states, the rule repeats none of its 23 refutations of findings naming one artifact alone: they refute the statistic, not the artifact. A model's reading of the same reports does not show the fall (−0.050 [−0.294, 0.123]). With one sentence added to the verdicts, saying that the test reads only the table's grouping columns, artifact findings with no limit rose against a session shown the same verdicts without it and run beside it: 1.183 against 1.033 per report (0.150 [0.032, 0.267]; the registered fall did not hold). Of the draft's artifact findings the verifier kept, the share stated with no limit rose by 0.122 [0.011, 0.227] per world (the registered fall did not hold); true findings changed by 0.000 [−0.059, 0.038]. A model's reading of the same reports does not show the rise (0.117 [−0.017, 0.255]). The session without the sentence is finding 43's session with the verdicts run again, and it holds fewer such findings than that session did (−0.183 [−0.283, −0.083]): two runs at different times differ, so this finding's two sessions are compared only with each other (finding 47).

## 🧩 What this says about verification

1. **A score rewards what can be checked:** most of the earlier version's gain was in code-checked records, and a line that only cites them adds 4.69 points without moving the hidden target; training on such a score was not tested.
2. **A random-row hold-out misses batch artifacts:** it refuted 0.075 of them, testing on new batches 0.875; the protocol's own split, by units the agent chooses, was not measured on planted worlds.
3. **Several runs together hold more of the hidden target than one, and nothing that reads the findings picks it out.** Nor do the verifier's refutations on 14 tasks (finding 38).
4. **A test on data separates where truth is known and reads something else on real data,** where most refutations say that an effect is not one size (finding 42), so a verifier must be measured against truth on the data it will judge; a sealed part of the same table checks replication, not truth (finding 44); so do laboratories withheld from multisite replication projects (finding 53).
5. **Domain evidence helped where it chose what to test, on planted worlds:** abstracts did not help the selector; column names chose columns that kept 0.965 of varying true effects. Given to the agent before it analyses, domain evidence did not lower its artifact findings by an amount 40 worlds can show (finding 34). On the benchmark's tables readers with the article accept 2 of the 8 processing labels (finding 37).

We expect the signal that separates true findings to come from tests on data, not from reading reports; here such a test is shown to tell true findings from artifacts only on planted worlds. Shown to the agent before its final report, the verdicts removed artifact findings that a second session alone kept, with no gain shown over removing the refuted findings (finding 36). On the benchmark's own tables, where a refuted finding may be a true effect that varies (finding 42), the agent shown the verdicts stated 76 of the 77 refuted draft findings with a limit and dropped 1; its report held 0.517 [0.392, 0.667] more true findings than the draft with its refuted findings removed, as a model reads that draft (finding 39); with the artifacts along a grouping that no column records, such findings still fell, through verdicts of not testable and refutations of the statistic a finding states, so a fall after verdicts is not evidence that the test found the artifacts (finding 43); with one sentence added that says what the test cannot see, artifact findings with no limit rose against the same verdicts without it (0.150 [0.032, 0.267] per report; finding 47). A verifier across runs would design a test that could refute each proposed result and run it on unseen data; the domain step only picks the columns the rule tests. Read apart on planted worlds, the unseen data carried the gain over the rule, and the designed test refuted fewer artifacts than plain replication on the same new batches (finding 40). Against a sealed part of each benchmark table, the designed test's refutations are not shown to separate the findings that held there from those that did not, and the findings the rule refuted held more often than those it kept (finding 44); on rows from other studies of one development table, the share holding among the findings the rule refuted, minus that among those it kept, was lower than on that table's sealed part (−0.139 [−0.259, −0.029]), and on neither part is a difference between the two shown (finding 46). Choosing among runs (findings 38, 40 and 44), accepting a change to the system itself (finding 41, on planted worlds; finding 56, against withheld laboratories) and an RL reward would each need that one signal, measured against truth.

## 🪞 What did not work, and why

[`docs/what_did_not_work.md`](docs/what_did_not_work.md) names the cause of every test that missed its registered result. Neither measure of truth rose, for four reasons:

- **The hidden target asks whether a run reached the source study's own analysis.** On the development tasks, which card it is explains 53.9% to 62.3%† of the variance of a card's level, the system's version 0.4% to 5.4%†. Every change worked on findings a run had already chosen.
- **Inside one table there was little room and no truth.** A check from outside a table came only with withheld laboratories, on 12 to 16 tables (findings 53, 55 and 56).
- **The score rewards records.** The earlier version's 8.78† points include 8.27† on record items checked by code (finding 7).
- **The levers were weak.** Every change was text, kit rules or a library for one fixed model. The later loops had better gates, and the gate on truth passed none of their proposals (findings 41 and 56). Whether the model or the protocol set the limit was not tested, because the agent's model never changed.

## 🔭 Next

- Measure the verdicts against a truth from outside the table: data collected and processed independently of it, or the people who made it. Rows from other studies of the same compilation, read on one development table, and laboratories withheld from 14 tables of multisite replication projects show replication across studies and laboratories, not truth (findings 42, 44, 46 and 53).
- With such a truth, build the verifier across runs on replication on new data (finding 40) and measure its choice among runs first (findings 44 and 46); then use it as the test a self-improving system must pass to accept a change (finding 41; on tables of multisite replication projects, against withheld laboratories, the gate accepted none of 9 proposals in finding 56); then as the reward in RL, with truth measured beside the score at every step. The RL step needs GPUs, because it trains the agent's model, and many API calls, because the verifier's model step reads every finding of every training run.
- Separate the model from the protocol, which this record cannot do because every agent run used one model: read the benchmark's own baseline with a stronger model on the same tasks and settings, and a protocol that records the research objective's main hypotheses before the split, beside a positive control that is given the development cards' hypotheses.
- Per finding the verifier returns kept, refuted or not decided, so a reward built on it has to be read against its refutation rate on random groupings with the same level sizes: 0.076 and 0.139 of the true findings on planted worlds, 0.095 of the benchmark's findings it decides; counting refutations would also punish true effects that vary (findings 35 and 42).
- Have the people who made each table label its grouping columns: readers of the article, sessions of one model, already reject most of the domain step's processing labels (finding 37).
- Show the agent the verdicts where the unrecorded grouping is related to recorded columns and the truth is not planted: where it is planted, finding 47's sentence is not shown to raise kept artifact findings with no limit and the adopted test's results lowered those it refuted (finding 54); and read, where the truth is not planted, the test that refuted more of the artifact between levels along groupings the recorded columns carry only in part (findings 45 and 52).
- Read full texts, databases and a search of the agent's own apart, on the benchmark's own tables and against a truth from outside the table: given together on tables of multisite replication projects, they are not shown to lower findings that fail in withheld laboratories (findings 48 and 55).

## ⚠️ Limits

- **Discovery and truth.** No adopted version raised the hidden target; the only sealed-truth reading is of the earlier version†. Finding 44 checks the baseline agent's findings one by one, each by its own statistic, on a part of each table sealed before the run; that is not a sealed-truth score and cannot be compared with one. Five later revisions each missed a registered gate or threshold (one moved the hidden target by +2.34†, with no interval, but lowered the run score), and recomputing shared results against the cards stopped at its validity checks (finding 28).
- **What the score's gain rests on.** Under the official judge the review phases and the protocol were not separated, and no equal-cost comparison was scored.
- **Judges and registrations.** Of the other judges' run-score comparisons, only protocol against baseline was read again without the prior-art item. The registrations are not public.
- **The comparison with the paper.** In the main readings all three systems ran with a 262K/32K context, where the paper's adapter uses 32K/8K. At 32K/8K (finding 57) only literature databases were reachable, and the provider accepted prompts beyond OpenScience's limit; the paper's server window is unknown.
- **Source studies.** Nothing kept an agent from its task's source study, as in the paper. At 32K/8K, of 32 protocol and 32 baseline runs, 1 and 0 cite theirs and 3 and 0 were shown theirs by a tool result (finding 57); the [example run](examples/dev_run_earthscience_01/README.md) cites its own. The main readings' runs were not scanned.
- **The verifier.** Its truth is planted: worlds of one generator, which also drew the new batches (finding 40), and independent noise added to the benchmark's tables and to those of two other public benchmarks (finding 51); the rule's authors chose every mechanism; the calibration of its verdicts was read on that planted truth alone (finding 49). 14 of the 32 held-out tasks have a table it can use. There, the agents' findings were checked only inside the same tables: the benchmark's findings in levels of a column the rule did not see (finding 42), and new runs of the baseline agent on 12 of those tasks on a part of each table sealed before the run (finding 44); both are replication, not truth; so is the reading against rows from other studies of one development table (finding 46) and against laboratories withheld from 14 tables of multisite replication projects (finding 53). The contrast rule was designed after the benchmark reading and because of it. An artifact along a grouping that no column records is reached only through recorded columns related to it, and less than in proportion to the relation (findings 43 and 45).
- **Domain evidence.** On the benchmark's tables literature was given to runs only as one file of 12 abstracts from one search on the title of the task's research objective, with a request to read it (finding 48); full texts, data on related questions and a search of the agent's own were given together only on tables of multisite replication projects (finding 55). The domain step's labels were measured against truth only on planted worlds, on claims built from the answer key, with names, descriptions and notes written by the people who wrote the rule and its worlds (a batch column is called, for example, `lab_run`); on the benchmark's tables (findings 33 and 35) readers with each study's article, sessions of one model, label processing 2 of the 8 columns it labels processing (finding 37). Guidance given before the agent analyses was measured only on planted worlds, from those texts, with one agent and one run per world and condition (finding 34).

## 📚 Relation to earlier work

None of the statistics is new. The rule is Cochran's Q (Cochran 1954) used as the invariance criterion of causal inference ([Peters, Bühlmann and Meinshausen 2016](https://arxiv.org/abs/1501.01332)). DiscoveryRSI ([Zhong et al. 2026](https://arxiv.org/abs/2610.23839)) takes no training targets from the records of its critique and compiler roles, since such roles "require their own evidence before receiving direct imitation targets" (its Appendix B.3); the verifier here is measured against planted truth (findings 22 and 35), and no training with it has run. What is added here: one registered test applied to every finding of agent runs across every grouping column, with its refutation and false-refutation rates on random twins read on planted worlds and on the benchmark's own findings ([more](docs/results.md#relation-to-earlier-work)).

## 📝 Citation

If you use the protocol, the verifier or the readouts in your research, please cite:

```bibtex
@misc{wang2026evidenceprotocol,
  title        = {Evidence Protocol for Science Agents on {TruthInsightBench}},
  author       = {Wang, Xiaoyuan},
  year         = {2026},
  howpublished = {\url{https://github.com/XiaoyuanWang111/evidence-protocol-tib}}
}
```

## 🙏 Acknowledgements

This work builds on [TruthInsightBench](https://github.com/TruthInsight-stack/TruthInsightBench), whose tasks, scoring program and OpenScience adapter it uses, and on OpenScience, the agent of every system compared here. We thank the TruthInsightBench authors for releasing the benchmark with its scoring program and adapters, and the authors of the studies behind its tasks for their data. [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) lists the files that derive from other projects and their licenses.

## 📄 License

Project-owned files are licensed under Apache-2.0 ([LICENSE](LICENSE)). Files that derive from other projects keep their own terms, listed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md): the fonts in `scripts/fonts/` are under the SIL Open Font License (`scripts/fonts/OFL.txt`), and the example run in `examples/` is computed from data under CC BY 4.0.

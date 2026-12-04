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

- **The score rises by 19.38 points.** An *evidence protocol* makes a science agent validate each finding on data it set aside. On the 32 held-out tasks of [TruthInsightBench](https://arxiv.org/abs/2609.05079) (TIB) it raises the agent's score from 59.84 to 79.22, 18.5 above the TIB paper's best system.
- **Neither measure of truth rises with it.** The *hidden target*, the score's part for matching two hidden findings (*cards*) of the source study, moves by −0.98 [−2.03, +0.12]. *Sealed truth*, a test of claims on data sealed before the run, moves by −0.015 [−0.104, +0.067]† in a registered test of an earlier version.
- **The score's gain holds at the paper's own context limits.** There the protocol scores 76.05, still above that system, and the hidden target moves by +0.94 [−0.31, +2.19], because the baseline's is lower at those limits (finding 57).
- **Why the score can rise alone.** In the earlier version's test most of the gain is in records checked by code (finding 7); the hidden target asks whether a run reached the source study's own analysis, not how its findings were checked.

![Summary of effects](figures/fig0_summary.png)

**The score rises; the two measures of truth do not.** Effects with 95% intervals; sealed truth† is the earlier version's, development judge; the dashed line marks the registered prediction, an effect below 0.15, which held.

- **A *verifier across runs* tests each proposed finding on the data.** On *planted worlds*, tables with known causes, it refuted 0.425 of the *artifacts* that agent runs reported (associations present in some batches only) and kept 0.987 of their true findings (finding 22). On the benchmark's findings a refutation mostly says that an effect is not one size (finding 42).
- **Shown the verifier's verdicts on its draft, the agent reports fewer artifacts:** 0.133 [0.017, 0.250] fewer artifact findings per final report on planted worlds (finding 36). On the benchmark's tables they also fall where the test cannot reach the artifacts, so the fall does not show that the test found them (finding 43).

**What would make it work:** a truth from outside the table, and tests large enough to see the gains sought ([below](#-what-did-not-work-and-why)).

† Reported from the experiment's log; no readout in this repository.

## 🎯 Five questions

| Question | What was done | Result |
|---|---|---|
| Does evidence found before the agent decides make its findings better? | Own validation; a domain step's guidance; the verifier's verdicts on the draft. | Own validation: better records, no sign of more correct findings (findings 5 and 8). Guidance: no fall shown in artifact findings (finding 34). Verdicts: fewer artifact findings on planted worlds (finding 36), and on the benchmark's tables also where the test cannot reach them (findings 39 and 43). |
| Does it beat the current best systems? | Held-out tasks, official judge. | Yes in run score: **79.22**, and **82.47** with the records line, against **60.68** for the TIB paper's best system; **76.05** at the paper's own context limits (finding 57). Most of the gain is in code-checked records (finding 7). |
| Can a domain's evidence be brought in at inference time? | Abstracts for the selector and for the agent; column names for the verifier. | Abstracts helped neither the selector (finding 20) nor the agent (finding 48). On planted worlds columns chosen from their names keep 0.965 of true effects that vary with a unit property, against 0.437 for every column (finding 32); readers with the article accept 2 of the 8 chosen on the benchmark's tables (finding 37). |
| Does the system improve itself as it is used? | Four loops with registered predictions. | Not shown: in the first, gates accepted 7 of 21† proposals where chance gives 4.2†, and the second held no registered prediction except one whose positive control failed; the verifier as the gate accepted 1 of 9 on planted worlds (finding 41) and 0 of 9 against withheld laboratories (finding 56), and the gate on truth passed none. |
| Is there a new form of verification? | A verifier across runs. | It separates artifacts from true findings on planted worlds (finding 22); on real tables a refutation mostly says that an effect is not one size (finding 42). |

## 🧭 Method

![One protocol run in six steps](figures/fig7_method.png)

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

Results are on the held-out tasks under the official judge unless marked; [`docs/results.md`](docs/results.md) has the 57 findings. Of the 102 predictions in the record, 64 held, 33 did not hold and 5 could not be read. The verifier's tests registered 1,241 predictions of their own: 1,135 held, 92 did not hold and 14 could not be evaluated.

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

The protocol scores **19.38** points above the baseline and **18.5** above the paper's best system; the registered predictions held, though they were registered after other judges had scored the same runs. Our baseline scores 59.84 against the paper's 59.45 for the same agent. Under five judges the difference is positive, from +15.5 to +24.9. At the paper's own context limits the difference is +24.07 [+21.69, +26.46] and the protocol, at 76.05, is above the paper's best system; our baseline there scored 51.98, 7.47 below the paper's own run of it (finding 57).

### What the score rewards

Only one test splits the gain by rubric item: a registered two-by-two test of the earlier version (development judge). There the protocol added 8.78 points [+6.98, +10.49]†: **+8.27**† on record items checked by code, in the format the kit writes, and +3.21† on the items the judge scores (the two parts overlap). Its effect on sealed truth was **−0.015** [−0.104, +0.067]†; the registered prediction, an effect below 0.15, held under three versions of the measure†.

![Score parts and sealed truth](figures/fig6_score_and_truth.png)

**Most of the protocol's points come from records checked by code; sealed truth does not move.** Top: the score and parts of it; bottom: sealed truth.

A records line that only cites the records raised copies of finished runs by **5.07** points (4.69 net of the judge's drift); in real runs its +2.87 is not confirmed.

### Cost

A protocol run makes about seven times the model calls of a baseline run. Spending about the same prompt tokens on seven baseline runs does not close the gap: the best of the seven, chosen with hindsight, scored **11.84** points [+9.29, +14.50] below one protocol run without the prior-art item, and 11.37 as scored (Sonnet judge).

### Choosing among runs

Under the official judge, an oracle that keeps the best level of each card over three runs gains **+1.98** over one protocol run. Nothing that reads the findings' text chooses reliably, and neither does the run the verifier refutes least: it holds +0.24 [−0.39, +0.83] more of the hidden target than a run at random, where the best run holds 1.73 more (finding 38). On planted worlds, the run that replication on new batches refutes least holds 0.144 [0.078, 0.215] fewer artifact findings per report than a run at random (finding 40); against a sealed part of each benchmark table, plain replication's choice is not shown to beat a run at random (finding 44).

### A verifier across runs

A model step (DeepSeek-V4-Flash) writes each finding's effect as code. A fixed rule computes that effect in each level of every grouping column and refutes the finding when the levels differ more than chance allows (Cochran's Q, Bonferroni over the columns, level 0.01). Every test was registered; findings 25, 27, 29, 30 and 32 to 56 say what was added after related readings.

![Verifier steps](figures/fig12_verifier_method.png)

**One finding through the verifier.** Dashed: added steps. Grey: the control.

- **On planted worlds the test separates, within limits.** Agent runs on 14 worlds wrote 413 findings. Of those the world's *answer key* covers, the rule refuted 0.425 [0.235, 0.632] of the 40 artifacts and kept 0.987 [0.958, 1.000] of the 79 true ones (finding 22). Its control is *random twins*, random groupings with a column's level sizes: on them the rule still refutes 0.076 and 0.139 of true findings (twins of the batch column and of a column nested in it), above its level 0.01, so each share refuted is read against the twins'. Its limits: with seven grouping columns instead of the batch column alone it refutes 0.295 of the artifacts instead of 0.561; it keeps only 0.340 of true effects that vary strongly between batches; and it refutes 0.011 of *artifacts between batches*, made by differences between batches (findings 23 to 25).
- **On the benchmark a refutation is the usual outcome, and mostly says that an effect is not one size.** The rule decides 259 of the 837 findings and refutes 0.714 [0.572, 0.792] of them, against 0.095 [0.040, 0.166] on random twins. With every level visible, 143 of the 185 refuted findings have the finding's sign in every level: the effect points the same way everywhere and differs in size (findings 27 and 42).
- **With truth planted in the benchmark's own tables, the rule stays near its level on true effects that are the same everywhere.** It refutes 0.010 [0.005, 0.019] of 1,260 such effects, 0.809 of those that vary along a column, and 0.784 [0.703, 0.862] of artifacts inside the levels of the column they were planted along (finding 35). When such an artifact lies instead along a hidden grouping that keeps a recorded column's labels on half of its rows, the verifier refutes 0.245 [0.141, 0.331] of the claims on it, against 0.688 when the grouping is the column itself (finding 45).
- **A contrast rule, which tests whether the effect on all rows exceeds that inside a column's levels, refutes planted artifacts between batches** (0.933 of claims from the answer key); on the benchmark its registered difference from random twins did not hold (findings 29 to 31).
- **On new data plain replication carries the separation; outside the visible table, what is checked is replication, not truth.** On new batches of a planted world, a test that a model designs for each result refutes fewer artifacts than plain replication (−0.333 [−0.393, −0.277]; finding 40). Against a sealed part of each benchmark table, the findings the rule refuted held there more often than those it kept (0.335 [0.166, 0.483]; finding 44). On rows from other studies of one development table, findings held less often than on sealed rows (−0.188 [−0.248, −0.130]; finding 46).

![Shares of findings refuted](figures/fig9_verifier_across_runs.png)

**Where the truth is known the test on data separates; on the benchmark it refutes most of what it can decide.** Shares refuted, 95% intervals; hollow: groupings that carry nothing.

### Domain evidence chooses what the verifier tests

A domain step labels each grouping column *processing* (part of how the data were made, such as a batch), *substantive* (a property of the units) or unknown from its name, sometimes with a description of the study; it sees no finding. The rule tests the processing columns.

- **Over the columns labelled processing from their names alone, the rule keeps 0.965 of the true effects that vary with a property of the units;** descriptions of the study did not raise it (0.953; finding 32).
- **On the benchmark's own tables the rule refutes more over both kinds of column than over random twins** (0.092 [0.018, 0.191] and 0.127 [0.031, 0.239] of all findings). With no truth label, neither excess is an error rate (finding 33).
- **Readers with each study's article reject most of the step's processing labels on those tables:** of the 8 columns it labels processing on 10 held-out tasks, two readers label 2 processing and 5 substantive (finding 37).

![Columns a domain step chose](figures/fig11_domain_evidence.png)

**Columns chosen from a domain step's labels, on claims built from the answer key.** Shares with 95% intervals: artifacts refuted (top and bottom), varying true effects kept (middle).

### Domain evidence before the agent decides

On 40 planted worlds, guidance from the domain step to test associations inside the levels of processing columns changed artifact findings per run by −0.075 [−0.300, 0.150] against the table alone (finding 34). On the benchmark's own tables, a file of 12 abstracts of earlier works changed findings per report that hold on a sealed part by 0.000 [−0.250, 0.188] (finding 48). On tables of multisite replication projects, giving the agent full texts, data and a search it steers is not shown to lower findings that fail in withheld laboratories (−0.083 [−0.250, 0.083]; finding 55).

### The verifier's verdicts before the final report

On 60 planted worlds two further sessions each turned the agent's draft into a final report, one of them shown the verifier's verdict on each finding. With the verdicts, artifact findings per report fell by 0.133 [0.017, 0.250] and true findings rose by 0.117 [0.017, 0.217], both as registered; the artifact is the kind the verifier's test is made for (finding 36). On 60 worlds built from the tables of 14 held-out tasks, each with five planted variables, artifact findings stated with no limit fell by 0.283 [0.116, 0.509] (finding 39). They still fell, by 0.233 [0.100, 0.400], when the artifacts lay along a grouping that no column records, which the test cannot reach (finding 43). Adding one sentence to the verdicts, that the test reads only the table's grouping columns, raised such findings by 0.150 [0.032, 0.267] against the same verdicts without it (finding 47); where the grouping is recorded in part, the rise was not seen (−0.070 [−0.179, 0.061]; finding 54).

## 🧩 What this says about verification

1. **A score rewards what can be checked:** most of the earlier version's gain was in code-checked records, and a line that only cites them adds 4.69 points without moving the hidden target; training on such a score was not tested.
2. **A random-row hold-out misses batch artifacts:** it refuted 0.075 of them, where testing on new batches refuted 0.875; the protocol's own split, by units the agent chooses, was not measured on planted worlds.
3. **Several runs together hold more of the hidden target than one, and nothing that reads the findings picks it out.** Nor do the verifier's refutations on 14 tasks (finding 38).
4. **A test on data separates where truth is known and reads something else on real data,** where most refutations say that an effect is not one size (finding 42), so a verifier must be measured against truth on the data it will judge; a sealed part of the same table and withheld laboratories check replication, not truth (findings 44 and 53).
5. **Domain evidence helped where it chose what to test, on planted worlds:** abstracts did not help the selector; column names chose columns that kept 0.965 of varying true effects (finding 32).

We expect the signal that separates true findings to come from tests on data, not from reading reports; here such a test is shown to tell true findings from artifacts only on planted worlds. Choosing among runs (findings 38, 40 and 44), accepting a change to the system itself (findings 41 and 56) and an RL reward would each need that one signal, measured against truth.

## 🪞 What did not work, and why

[`docs/what_did_not_work.md`](docs/what_did_not_work.md) names the cause of every test that missed its registered result. Neither measure of truth rose, for four reasons:

- **The hidden target asks whether a run reached the source study's own analysis.** A card holds a number on the authors' own path, and every change worked on findings a run had already chosen.
- **Inside one table there was little room and no truth.** A check from outside a table came only with withheld laboratories, on 12 to 16 tables, and it reads replication (findings 53, 55 and 56).
- **The score rewards records.** The earlier version's 8.78† points include 8.27† on record items checked by code (finding 7).
- **The levers were weak.** Every change was text, kit rules or a library for one fixed model, and the gate on truth passed none of the later loops' proposals (findings 41 and 56). Whether the model or the protocol set the limit was not tested, because the agent's model never changed.

**What the tests could see.** The smallest effect a test shows with power 0.80 at the two-sided level 0.05 is 2.80 times its standard error; the sizes below are computed from the released readouts ([`sources/power_and_headroom.json`](sources/power_and_headroom.json)). On the 32 held-out tasks the hidden-target comparison could show a gain of 1.55 points or more. At one run per system and task, a gain of +1.0 needs 114 tasks and +1.5 needs 51, and TIB has 32 held-out tasks, so a small gain could go unseen; but a gain of +1.0 or more is excluded for this protocol under the official judge, Sonnet and Haiku (upper ends +0.12, −0.08 and +0.91). The records line in real runs read +2.87 where its test could show 4.47 (finding 10). Against withheld laboratories, the tests of the verifier's verdicts on 14 tables and of the library on 12 could show 0.20 and 0.24 (findings 53 and 55); effects of the size they read need 99 to 117 tables.

**Room left on the hidden target.** Under the official judge one protocol run, averaged over its three seeds, reaches 5.76 of 10 on the hidden target, the best level of each card over three runs 7.73 (finding 16); 10 of the 64 held-out cards were reached by no protocol run, so no choice among those three runs can exceed 8.44. On the development tasks, which card it is explains 53.9% to 62.3%† of the variance of a card's level, the system's version 0.4% to 5.4%†.

Of the later revisions, one cleared the registered +1.0 on the hidden target of the held-out tasks: adding a list of the task's main phenomena moved it by +2.34† against the mean of two protocol runs, with no interval, but lowered the run score by 2.33†, where the same gate allowed a fall of at most 2.0.

## 🔭 Next

What would make it work, each step with the size of test it needs ([`sources/power_and_headroom.json`](sources/power_and_headroom.json)):

- **A truth from outside the table:** data collected and processed independently of it, or labels from the people who made it. At the designs of findings 53 and 55, effects of the size findings 46 and 48 saw need 30 to 33 tables, where 14 and 12 were read.
- **Separating the model from the protocol:** the benchmark's own baseline with a stronger agent model on the same tasks and settings, read with several runs per task, since 32 tasks at one run per system and task can show only about 1.88 points on the hidden target.
- **A change aimed at which analysis the agent does,** starting from the main phenomena and read with an interval: one run against two protocol runs on the 32 tasks could show 1.86 to 2.17 points, below the +2.34† it read. Beside it, a protocol that records the research objective's main hypotheses before the split, with a positive control given the development cards' hypotheses.
- **Loops built to see an effect:** a positive and a negative control and the power computed first; a final test of about 104 worlds for finding 36's 0.133, and a gate on truth of about 60 worlds per proposal and round (finding 41 ran 40 and 24).
- **Then the verifier as the gate and the reward in RL:** built on replication on new data (finding 40) and measured first in its choice among runs (findings 44 and 46), then as a self-improving system's gate (findings 41 and 56) and as the reward, read against its refutations on random twins, with truth measured beside the score at every step. The RL step needs GPUs, because it trains the agent's model, and many API calls, because the verifier's model step reads every finding of every training run.

## ⚠️ Limits

- **Discovery and truth.** No adopted version raised the hidden target, and the only sealed-truth reading is of the earlier version†; finding 44's check on a sealed part of each table is not a sealed-truth score. Five later revisions each missed a registered gate or threshold, and recomputing shared results against the cards stopped at its validity checks (finding 28).
- **What the score's gain rests on.** Under the official judge the review phases and the protocol were not separated, and no equal-cost comparison was scored.
- **Judges and registrations.** Of the other judges' run-score comparisons, only protocol against baseline was read again without the prior-art item. The registrations are not public.
- **The comparison with the paper.** In the main readings all three systems ran with a 262K/32K context, where the paper's adapter uses 32K/8K. At 32K/8K (finding 57) only literature databases were reachable, and the provider accepted prompts beyond OpenScience's limit; the paper's server window is unknown.
- **Source studies.** As in the paper, nothing kept an agent from its task's source study. At 32K/8K, 1 of 32 protocol runs and 0 of 32 baseline runs cite theirs, and 3 and 0 were shown theirs by a tool result (finding 57); the [example run](examples/dev_run_earthscience_01/README.md) cites its own. The main readings' runs were not scanned.
- **The verifier.** Its truth is planted, from one generator and from noise added to real tables (findings 40 and 51), and its calibration was read on that truth alone (finding 49). 14 of the 32 held-out tasks have a table it can use; there its checks read replication, not truth (findings 42, 44, 46 and 53). The contrast rule was designed after the benchmark reading and because of it.
- **Domain evidence.** The domain step's labels were measured against truth only on planted worlds, on claims built from the answer key, with names and notes written by the people who wrote the rule and its worlds. Literature reached the benchmark's tables only as one file of 12 abstracts (finding 48).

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

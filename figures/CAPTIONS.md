# Figure captions

Systems, judges and terms are defined in [`README.md`](../README.md) and [`docs/results.md`](../docs/results.md), which holds the findings. Each figure is a `.png` (300 dpi) and a `.pdf`, made by its script in `scripts/` from the file in `data/` named in its caption; `scripts/build_data.py` writes every data file from the readouts in `sources/`. Text is set in Computer Modern (`scripts/fonts/`). Grey means something different from figure to figure: the baseline in figures 1 and 2, the runs that got no line in figure 4, predictions that could not be read in figure 5, the rows other than the run score or the protocol in figures 6 and 7, five findings at random in figure 9, and findings whatever their cause, or of unknown truth, in figures 10 and 11.

## Figure 0. The score rises; the two measures of truth do not

**How to read.** Three panels, each the protocol's effect with its 95% interval; the line at 0 is no effect. Each panel has its own scale. Left: run score (0 to 100), protocol − baseline. Middle: hidden target (0 to 10), protocol − baseline, in the same runs. Right: sealed truth (−1 to +1), the protocol's effect in the registered two-by-two test of the earlier version; the dashed line marks the registered prediction, an effect below 0.15, which held.

**Details.**
- Left: 32 held-out tasks under the official judge, the baseline (one seed) against the protocol (two seeds), paired by task; +19.38 [+16.97, +21.88], a registered prediction that held.
- Middle: the same runs and pairing; −0.98 [−2.03, +0.12]. Descriptive.
- Right: the first version of the measure, development judge; −0.015 [−0.104, +0.067]. The prediction held under all three versions of the measure (figure 7).
- The right panel is from an earlier test, with the earlier version of the protocol and another judge, so the three panels are not one experiment.

**Files.** `figures/fig0_summary.png` / `.pdf`; data `data/fig1_official_heldout.json`, `data/fig2_score_components.json` and `data/fig7_score_and_truth.json`; script `scripts/make_fig0_summary.py`.

## Figure 8. One protocol run in six steps, and what the final system adds

**How to read.** The phases of one run of the protocol, in order, in two rows of three. Below them, the records line, which only the final system writes, and the kit, whose records run alongside every step. The figure holds no data.

**Details.**
- Steps 1 to 3 are the split turn and the main turn: the agent sets units aside with the kit before it reads the task prompt, then forms and locks each finding on the other units, and runs each locked rule once on the units set aside.
- Step 4 is the discovery turn and the self-review turn. Step 5 is the referee, a separate process with the same model that cannot write into the agent's records. Step 6 is the revision turn.
- The final system adds the records line when the run ends. [`code/README.md`](../code/README.md) lists the phases and the files.

**Files.** `figures/fig8_method.png` / `.pdf`; script `scripts/make_fig8_method.py`.

## Figure 13. The verifier writes each finding's effect as code and refutes the finding when that effect differs between the levels of a grouping column more than chance allows

**How to read.** Steps 1 to 4 follow one finding in the order the code runs it. The rule computes the finding's effect on each level of every grouping column and refutes the finding when the effects differ more than chance allows (Cochran's Q, Bonferroni over the columns, level 0.01). Dashed boxes are two additions: the domain step chooses the columns; the contrast rule also refutes. Grey: the control; shares of refuted findings are read against it. The forest plot is schematic; the figure holds no data.

**Files.** `figures/fig13_verifier_method.png` / `.pdf`; script `scripts/make_fig13_verifier_method.py`, which reads the figure's constants from `code/verifier/rule/`.

## Figure 1. The protocol scores 19 points above the baseline; added to finished runs, the records line adds 5 points

**How to read.** Left: mean run score (0 to 100) over the 32 held-out tasks under the official judge, with 95% bootstrap intervals over tasks, for each seed and for both seeds together. The dashed line is the best system of the benchmark paper on the same tasks (60.68). Right: the paired change in run score from the records line, copy − original. Dot: mean. Bar: ± 1 SE over runs. Dashed line: the registered threshold (+1.5). The hollow dot is the control: the runs that got no line.

**Details.**
- Baseline: one seed, 32 runs. Protocol: two seeds, 32 runs each; the bar for both seeds is the mean over 64 runs. Records line: the same 64 runs as copies, with the line added after the runs ended. The copies are not new runs.
- Intervals of the left panel: 95% percentile bootstrap over tasks (10,000 task resamples; two seeds averaged per task first), computed by `scripts/run_readouts/heldout_official_scores.py`, which reproduces the registered intervals exactly. The benchmark paper's own OpenScience run scores 59.45 on these tasks.
- Right panel: all 64 runs, each seed (32 runs), the 53 runs that got a line, and the 11 runs that got none, which are the registered control for drift of the judge between the two scorings. Values as printed by the registered readout. The SE over runs treats the two seeds of a task as independent; over tasks the 95% interval of the change is [+3.86, +6.25].
- Held-out values are aggregates only.

**Files.** `figures/fig1_official_heldout.png` / `.pdf`; data `data/fig1_official_heldout.json`; script `scripts/make_fig1_official_heldout.py`.

## Figure 2. The gain is in quality and yield; the hidden target does not rise

**How to read.** The four parts of the run score on the 32 held-out tasks under the official judge: quality (0 to 80), hidden target (0 to 10), yield (0 to 10) and penalty (0 to 10, subtracted). Bars: mean over tasks, with 95% bootstrap intervals over tasks. Each panel has its own axis, from 0 to that part's maximum. The two lines under a panel give the paired differences.

**Details.**
- Systems: the baseline (one seed, 32 runs), the protocol (two seeds, 64 runs) and the protocol with the records line (the same 64 runs as copies).
- First line under a panel: protocol − baseline, paired by task, with its 95% interval. Quality, hidden target and yield are as registered; the penalty difference was computed for this figure.
- Second line: the records line, copy − original, with its SE over the 64 runs.
- Intervals of the bars: as in figure 1.

**Files.** `figures/fig2_score_components.png` / `.pdf`; data `data/fig2_score_components.json`; script `scripts/make_fig2_score_components.py`.

## Figure 3. The two judges agree on a card's object and differ most on its core number

**How to read.** A hidden-target card is full when one finding matches its object, scope, direction and core number. Panel A: the share of card judgments in which each dimension matches, and in which all four match, under Claude Sonnet 5.5 and under the official judge. Panel B: the same shares under the official judge, by system, with counts. All data are from the 8 development tasks.

**Details.**
- Panel A: Sonnet, 246 judgments in 123 scored runs (a second judge pass over the same run counts as a run); official judge, 86 judgments in 43 runs. The counts were derived from recorded percentages; each derivation has exactly one solution.
- Panel B: the baseline (16 judgments, 8 runs), the protocol (32 judgments, 16 runs over two seeds) and two later revisions of the protocol, one seed each: the plain-values revision, in which each finding opens with a block of plain full-data values, and the main-phenomena revision, which adds a list of the task's main phenomena (16 judgments, 8 runs each).
- The data file holds two more sets of rows that the figure leaves out: one revision that was scored on 3 of the 8 tasks only, and a paired comparison on 6 of the tasks.
- No interval is drawn. Judgments of the same card and run are correlated (which card it is explains 54% to 62% of the variance of card levels), and no readout gives an interval for these shares.

**Files.** `figures/fig3_hidden_dimensions.png` / `.pdf`; data `data/fig3_hidden_dimensions.csv`; script `scripts/make_fig3_hidden_dimensions.py`.

## Figure 4. The records line raises the run score of finished runs under both judges; the hidden-target change stays within ±0.5

**How to read.** Paired change, copy − original, in run score (left) and hidden target (right), with the same judge and settings for copy and original. Dot: mean. Bar: ± 1 SE. Grey hollow dots: the runs that got no line. Dashed line (left): the registered threshold +1.5. Shaded band (right): the registered band ±0.5. Scores from different judges are on different scales, so only changes within a row should be compared.

**Details.**
- Row 1: 8 development tasks, 48 runs (three seeds of the protocol and three of a later revision), Claude Sonnet 5.5; the originals are the mean of two earlier judge passes. Control: the 14 runs that got no line.
- Row 2: 32 held-out tasks, 64 runs of the protocol, Claude Sonnet 5.5. Control: 11 runs with no line.
- Row 3: 8 development tasks, one later run of the protocol per task, Claude Sonnet 5.5; each task is the mean of two judge passes per side. It has no no-line control, and no threshold was registered for this comparison.
- Row 4: the same 64 held-out runs as row 2, official judge. Control: 11 runs with no line.

**Files.** `figures/fig4_records_line_tests.png` / `.pdf`; data `data/fig4_records_line_tests.csv`; script `scripts/make_fig4_records_line_tests.py`.

## Figure 5. Of the 102 predictions of the record, 64 held, 33 did not hold and 5 could not be read

**How to read.** One row per test, in seven groups. Each square is one prediction of that test: filled blue if its threshold was met, red if it was not, grey if it could not be read. The number at the end of a row counts the predictions that held.

**Details.**
- The record holds the registered predictions of findings 1, 2, 4, 5, 9 to 11, 16 to 21 and 57 of `docs/results.md`, of further tests of the records line and of the final system on development tasks, of the later revisions of the protocol and of the diagnosis of the hidden target; findings 3 and 12 are descriptive, and findings 6 to 8, 13 to 15 and the other lines of work keep no row in it.
- Every threshold was written down before the reading it predicts was made; where related data existed or had been seen earlier, the finding says so (findings 2 and 16 to 21). Two of the five grey squares are predictions of a revision that was not run; the one for its held-out stage had no criteria set.
- One red square met its threshold as first read; it is counted as not held because the score it was read with held an item given only to findings matched to a card (finding 19).
- `data/predictions.csv` gives each prediction in words, with its test, outcome, status and readout file.
- The registrations are not public, so a reader cannot verify when they were written.

**Files.** `figures/fig5_prediction_record.png` / `.pdf`; data `data/predictions.csv`; script `scripts/make_fig5_prediction_record.py`.

## Figure 6. In real runs the records line adds 2.87 points, with a 95% interval that includes 0

**How to read.** Left: mean run score over the 32 held-out tasks under the official judge, with 95% bootstrap intervals over tasks, for the protocol (the control) and the protocol with the records line (the final system). Right: the paired differences, final system − control, for the run score and its four parts, as means over tasks with 95% bootstrap intervals. The short dashed marks show the two thresholds registered for these rows.

**Details.**
- One new seed per system, 32 runs each; the two runs of a task ran side by side. The design, the thresholds and the readout scripts were registered before any of these runs existed.
- Registered predictions. Run score: a mean of at least +2.5 and a 95% lower bound above 0. The mean passes and the interval includes 0, so it does not hold. Hidden target within ±1.5: holds. Every report of the final system carries exactly the lines the records-line tool would write: holds, 32 of 32. At least 31 of 32 runs completed for each system: holds. Final system minus the best system of the benchmark paper, lower bound at least +15: holds, +21.79 [+18.64, +24.93].
- A check registered with the runs looked for a run of one system using the other system's kit. No logged call names another kit, and the 32 reports of the control hold no records line. In 3 runs, 32 calls set the search path of Python modules to a path that names no kit; without the 3 tasks concerned the difference is +3.18 [+0.08, +6.54] on 29 pairs (descriptive).

**Files.** `figures/fig6_heldout_confirmation.png` / `.pdf`; data `data/fig6_heldout_confirmation.json`; script `scripts/make_fig6_heldout_confirmation.py`.

## Figure 7. Most of the protocol's points come from records checked by code; sealed truth does not move

**How to read.** Top: the effect of the protocol on the benchmark's run score and on parts of it. Bottom: the effect of the protocol and of the review round on sealed truth, under three versions of the measure. Dot: mean over tasks. Bar: 95% bootstrap interval over tasks. Dashed line (bottom): the bound registered for the protocol's effect, below 0.15.

**Details.**
- A registered two-by-two test of the earlier version of the protocol and of the review round: four systems, three seeds, 271 runs, development judge.
- The parts in the top panel overlap and are not a full breakdown: yield, penalty and other terms are left out.
- Sealed truth: 30% of a task's data units are sealed before the run; then each numeric claim of the report is tested on them. The scale runs from −1 to +1. The three versions of the measure differ in how a claim is turned into a test and in which verdicts count as real tests.
- Source: reported from the experiment's log; no readout in this repository.

**Files.** `figures/fig7_score_and_truth.png` / `.pdf`; data `data/fig7_score_and_truth.json`; script `scripts/make_fig7_score_and_truth.py`.

## Figure 9. Several runs hold more of the hidden target than one; nothing that chooses without the cards reliably gets it

**How to read.** One row per way of choosing among the runs of a task. Dot: the hidden target (0 to 10) of the choice minus that of one run, as a mean over held-out tasks; bar: 95% bootstrap interval over tasks, paired by task. The line at 0 is one run. Hollow marks the readings that use the cards: the oracle (first row), which takes each card at its best level over the runs, and, in the bottom panel, every finding of the five groups that most runs share. Grey: five findings drawn at random.

**Details.**
- Top: the official judge's scores of three protocol runs per task, 32 tasks. Bottom: the development judge's scores of four runs per task (two of the protocol, two of the version before the released one), on the 31 held-out tasks where all four runs were scored.
- A selector chooses five findings, about as many as one run reports; a card counts at the level of a run whose matched finding was chosen. The run with the best quality score is one whole run.
- The model is DeepSeek-V4-Flash, the agent's own model, at temperature 0. "Five most important": it is given the research objective, the data guide and the candidates and names the five most important results (three orderings, points by rank). "With earlier literature": the same, with abstracts of 12 works published before the task's knowledge boundary, the task's own source removed. "Shared by most runs": it groups the candidates that state the same result, and the five groups found by the most runs are taken; each group is represented by its finding with the best judge score, or, with no judge score, by the finding it ranked highest with the abstracts.
- The judge's per-finding scores and the card matches come from the same scoring.
- Bottom panel: the judge's per-finding score is read without rubric item "frozen search for prior art" (6 points of a finding's score). The development judge scored without a working search, so the item got points only from the search result stored with a card: 167 of the 178 findings matched to a card carry it and none of the 448 others, and a selector that reads the score as given reads the cards. As scored, the five best-scored findings gain +0.79 and the shared results with the judge's pick +1.51. The official judge searched for every finding: all 470 findings carry the item, and the top panel is the same with and without it.
- The development-judge rows come from the second pass of the selectors, with the same prompts at temperature 0; the first pass gave 6.37 instead of 6.77 for the model's five most important.

**Files.** `figures/fig9_choosing_among_runs.png` / `.pdf`; data `data/fig9_choosing_among_runs.json`; script `scripts/make_fig9_choosing_among_runs.py`.

## Figure 10. Where the truth is known the test on data separates; on the benchmark it refutes most of what it can decide

**How to read.** One row per reading. Dot: the share of findings refuted (0 to 1); bar: 95% bootstrap interval, over worlds on planted worlds and over tasks on the benchmark. Colour: the finding's cause in a planted world, from the world's key: red circles an artifact planted inside batches, red diamonds an artifact made between batches, blue a true effect; grey: all findings whatever their cause, and the benchmark's findings, whose truth is not known. For true findings the share refuted is one minus the share kept. Hollow: the same check on a grouping that carries nothing, a random grouping with the batch sizes or a random twin of each grouping column with the same level sizes on the same rows. In the top panel each check has two rows, one for artifact findings and one for true findings, labelled in colour beside the axis.

**Details.**
- The verifier: a model step (DeepSeek-V4-Flash) writes each finding's claim and an effect function from the finding's text and the public table; the rule computes the effect inside each level of every grouping column of the table and refutes the finding when the effects differ between levels more than chance allows (Cochran's Q, Bonferroni over the columns, level 0.01). The within-level test also refutes a finding whose effect pooled inside the levels is not distinguishable from zero.
- Top panel: findings that agent runs wrote on 14 planted worlds (finding 22). Agreement between runs refutes a finding that fewer than two runs state; testing on new batches uses units that no run has.
- Second panel: fresh planted worlds, 40 per setting, each setting removing one condition of the base worlds; scripted findings, texts that a script wrote from the claims in each world's key, from which the model step reads the claims back (findings 23 to 25). The same readings from claims built from the answer key are in Table 4 of `docs/results.md`.
- Third panel: two runs of the baseline agent on each of 30 fresh worlds that hold an artifact made between batches as well as the one inside batches (finding 26).
- Bottom panel: the findings of the 14 held-out tasks that have a table with a usable grouping column (finding 27). The first two rows count only the findings the rule decides (refuted or survived), the last two all findings. Aggregates only.
- A finding without an evaluated effect counts as not refuted, except in the first two rows of the bottom panel.
- The contrast rule, read on the same agent runs and the same benchmark findings, is in figure 11.

**Files.** `figures/fig10_verifier_across_runs.png` / `.pdf`; data `data/fig10_verifier_across_runs.json`; script `scripts/make_fig10_verifier_across_runs.py`; readout files `sources/verifier_*.json`.

## Figure 11. Where the truth is known the contrast rule refutes the artifact between batches and almost nothing else; on the benchmark its refutations cannot be told from those on random twins

**How to read.** One panel per test, one row per rule and grouping, one column per class of findings. Dot: a share of findings (0 to 1), refuted, or kept for true effects; bar: its 95% bootstrap interval, over worlds on planted worlds and over tasks on the benchmark; the number beside it is the estimate, with three decimals, and in the benchmark's last column the estimate with its interval. Colour: the finding's cause in a planted world, from the world's key: red diamonds the artifact made between batches, red circles the artifact planted inside batches, blue true effects; grey: all findings whatever their cause, and the benchmark's findings, whose truth is not known. Hollow: the same rule on a grouping that carries nothing, a decoy grouping, a random grouping with the batch sizes, or a random twin of each grouping column with the same level sizes on the same rows. The four rules are read on the same findings and the same bootstrap draws.

**Details.**
- The contrast rule: on one grouping column, the finding's effect on all rows against its effect pooled inside the column's levels. It refutes the finding when the effect on all rows has a z of at least 1.96, exceeds the pooled effect by a one-sided test from the same bootstrap resamples (Bonferroni over the columns, level 0.01), and the pooled effect has a z below 1.96. The combined rule refutes a finding when the rule or the contrast rule does. The rule and the rule with the within-level test are those of figure 10.
- First panel: fresh planted worlds, 40 per setting, with claims built from the answer key and no model (finding 29). The first three columns are the worlds with an artifact made between batches beside the one inside batches; the last column is the worlds whose true effects vary strongly between batches. These tables have one grouping column, the batch, so the rule over every column is the rule over the batch column.
- Second panel: the same four columns with the effect functions the model step wrote from the text of the 1,518 scripted findings of figure 10's second panel, run again with the contrast rule's statistic (finding 29).
- Third panel: the 284 findings that agent runs wrote on 30 worlds with an artifact between batches, the runs of figure 10's third panel, their stored effect functions run again with the contrast rule's statistic (finding 30). 13 findings state the artifact between batches, so that column's intervals are wide. The intervals come from other bootstrap draws than figure 10's.
- Fourth panel: the 413 findings that agent runs wrote on 14 base worlds, which hold no artifact between batches, the runs of figure 10's first panel, their stored effect functions run again over seven grouping columns (finding 30). Hollow rows: the decoy grouping, and a random twin of the column nested in batch.
- Bottom panel: the 837 findings of the 14 held-out tasks of figure 10's bottom panel, their stored effect functions run again (finding 31). Filled rows: the data's own grouping columns; hollow rows: their random twins. The first column counts only the findings each rule decides (refuted or survived), the second all findings; the third is the difference of the second between the data's groupings and the twins. The registered primary prediction on the contrast rule's difference, a lower end of at least 0, did not hold (lower end −0.002). Aggregates only.
- On a grouping that carries nothing the contrast rule refutes at most 1 of 166 findings of planted worlds (second panel) and 1 of the 413 findings of the fourth panel on the random twin of the nested column.
- A finding without an evaluated effect counts as not refuted, except in the bottom panel's first column.

**Files.** `figures/fig11_contrast_rule.png` / `.pdf`; data `data/fig11_contrast_rule.json`; script `scripts/make_fig11_contrast_rule.py`; readout files `sources/verifier_contrast_rule_*.json`.

## Figure 12. Over the columns that a domain step labels processing from their names alone, the rule keeps 0.965 of the true effects that vary along a substantive column, and descriptions of the study did not raise it (0.953); for the artifact inside batches a note on the batch column adds refutations and stays below the batch column alone

**How to read.** One panel per class of findings and rule, one row per kind of evidence that a domain step reads before it labels each grouping column, one column per selection of columns made from its labels: the processing columns, the noted ones among them, and the processing columns with half of the level given to the noted ones (the registered primary selection). In each cell the filled mark is the rule over the selection and the hollow mark below it the same rule over random columns as many as the selection holds; the number right of the cell's axis is the filled mark's estimate, with three decimals. Dot or diamond: a share of findings (0 to 1), refuted, or kept for true effects, as each axis names it; bar: its 95% bootstrap interval over worlds. Dashed line: the same rule over every grouping column; dotted line: over the batch column alone; neither depends on the evidence, and the panel's heading gives both. Colour: the finding's cause from the world's key: red circles the artifact planted inside batches, red diamonds the artifact made between batches, blue true effects.

**Details.**
- Fresh planted worlds, 40 per setting, each with the seven grouping columns of finding 23: the batch column, one nested in it, one crossed with it and four uninformative columns of 3, 5, 10 and 20 levels. Claims are built from the answer key, with no model step for the claims (finding 32).
- The domain step: the verifier's model reads the names of the table's grouping columns, each with its number of levels and the rows of its smallest and largest level, and, under the last three kinds of evidence below, a description of the study and of each column; it sees no finding, effect, key or result of a rule. It labels each column processing, substantive or unknown, and notes a column when the texts state that the conditions of measurement changed between its levels; it is asked twice, with the columns in two orders, and a column keeps a label only when both answers give it.
- Rows: names hidden, neutral column names and no text; column names alone, the names and no text; descriptions, the names with a paragraph on the study and a sentence on each column; descriptions and note, with a note that the conditions of measurement changed between the batches; descriptions and wrong note, the same note on an uninformative column presented as processing. With the names hidden the step labelled every column unknown in all 40 worlds, so every selection is every column.
- The processing columns are every column when the step labels none processing; the noted columns are the processing columns when none is noted. Random columns: the exact mean over every set of that many of the seven columns.
- Top panel: the rule (figure 10) on the 132 artifact findings of the worlds with seven grouping columns. Middle panel: the rule on the 403 true findings of worlds whose true effects vary along the crossed column, a substantive one, with a slope whose standard deviation between its levels is half its size. Bottom panel: the contrast rule (figure 11) on the 106 findings of the artifact made between batches.
- The column names, the descriptions and the notes were written by the people who wrote the rule and its worlds (a batch column is called, for example, `lab_run`), and the note names the batch column outright. The readings with the names alone and with the descriptions were not compared by a paired test.

**Files.** `figures/fig12_domain_evidence.png` / `.pdf`; data `data/fig12_domain_evidence.json`; script `scripts/make_fig12_domain_evidence.py`; readout file `sources/verifier_domain_evidence_planted_worlds.json`.

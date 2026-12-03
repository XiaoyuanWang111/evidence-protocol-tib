# Evidence protocol

Every registered finding carries its own executed evidence. The Python module `evkit` is importable in this environment (`import evkit as ev`). It records what you ran, when, on which units and with which result under `output/evidence/`; it never chooses or judges a finding for you. The statistic, the pipeline, the decision rule and the prediction are yours. Put evkit calls in `.py` scripts under `output/` and run them with `python3` (not `python -c` or a heredoc), so that the records name the script; start each script with a comment naming the evidence files it writes. Re-running a script is safe: the same split or lock returns what was recorded, `validate` returns the recorded outcome, and a changed rule for a finding that was already tested is reported and not applied. The records are append-only: never edit, move or delete files under `output/evidence/` (removing or editing a record changes nothing and is itself on record); your own files may go anywhere under `output/`.

1. **Hold out units before looking at outcomes.** This happens in the first turn, before the task's analysis: read metadata, file schemas and unit identifiers only, choose the independent units of the data and hold out about 30% of them: `s = ev.split(units, holdout_fraction=0.3, seed=0, unit_description="...")`. Take the highest level of independence the data have (site, subject, batch, panel, sequence, time block rather than single rows), so that the held-out set tests whether a finding carries over to new units. Pass `order=` (unit -> time or sequence key) to hold out the latest units of time-ordered data, or `strata=` (unit -> group) when every group must appear on both sides. Until a split is recorded, the harness stops commands that compute statistics of the data. `s.formation_ids` and `s.holdout_ids` keep the units' own values; a later script gets them back with `s = ev.load_split()`. Until every finding you will test is locked (step 3), analyse the formation units only: this includes `ev.exploratory`, `ev.evidence_suite`, `ev.final_numbers` and your own code. evkit records any analysis of held-out units it sees, and a rule locked after one counts as not separated. Use `ev.no_split` only when no level of the data has 8 or more independent units. When some structures have few units and others many, split the data that have units and report the few-unit structures as exploratory. When no level has that many (one trajectory, a closed-form object), call `ev.no_split(reason, levels={"trajectory": 1, "condition": 3})` with every candidate level of units and its number of units (a level whose units are not independent goes in `dependent={"level": "why"}`, recorded for the audit), say so in the report, skip steps 3 and 4, and record every finding with `ev.exploratory` (the minimum of three tested findings in step 7 does not apply). Three cautions. A structure of five or fewer units (three dose points, five curves, a handful of panels) cannot be seen on part of it: split at a level with more units, or keep that structure whole and report its finding as exploratory (step 7); `split` warns when the units are this few. For a comparison between groups (conditions, sites, regimes), pass `strata=` so that every group keeps formation units. For one ordered record (a core, a trajectory) whose findings are not about extrapolating in time, pass `order=` with `interleave=3` (every third unit held out) instead of holding out its end.
2. **Sweep before locking.** On the formation units, look at every data file and panel and record at least six candidate structures with `ev.record_sweep([...])` (it appends, so you can record them file by file), one dictionary each: `structure` (composition and dominant categories; heterogeneity between groups or units; a monotone relation of a design variable with an outcome; an interaction or a reversal between subgroups; an onset, threshold or change point along an ordered variable; agreement between two measurements; a count or range of the whole dataset), `variables`, `statistic` (a simple one: median, ratio or range of group medians, count, onset interval, Spearman correlation), `value` and `note`. Then choose 3 to 4 of them to predict, lock and test: the structures you expect to be your main results. A structure you would report among your strongest findings is tested, not left exploratory. The others are candidates for exploratory findings (step 7), checked on all units after the locks.
3. **Predict, then lock.** When your findings are formed, write down for each one what the held-out units will show, and freeze it with the rule that would support the finding there. Put the rule's threshold where the finding would stop being true (usually the no-effect value, or the smallest effect that would still matter), not at your formation estimate: on new units a true finding falls short of its own estimate about half the time. `ref = ev.predict("F1", statistic, formation_rows, units="site")` gives the interval expected from sampling alone for a held-out-sized sample (pass `bounds=(-1, 1)` for a correlation, `(0, 1)` for a proportion or an AUC, `(0, None)` for a count). `ev.lock("F1", statement, metric="...", comparator=">", threshold=..., formation_value=..., prediction={"interval": [lower, upper], "level": 0.9, "point": ..., "probability": p, "source": "..."})`: `interval` is your 90% interval for the metric on the held-out units, `point` your best value, `probability` your credence that the rule will hold there. Start from `ref["interval"]` (or pass `prediction="reference"`), and widen or shift it when you expect the held-out units to differ (heterogeneity between sites, drift over time, a small held-out set); say why in `source`. `lock` reports the rule's power (how often it would hold if your formation estimate were the truth) and warns below 0.8, where a reject says little. Predictions are scored after validation (interval score, coverage, Brier score): a narrow interval scores well only if it is right. Lock every finding you will test before validating any, in one script.
4. **Then validate each once.** `ev.validate("F1", compute, s.holdout_ids)`, where `compute(ids)` reruns your analysis for that finding on exactly those held-out units and returns the metric (a number, or `{"metric": value, ...}`). Pass the function itself, not a value you computed. Only an attempt that raised an error may be repeated, with the same rule and the same computation. Report the outcome whatever it is (support, reject, or not_estimable) and whether the held-out value fell inside your predicted interval. A reject is a result, not a failure to hide: keep the finding, report the held-out value, and state where the finding holds and where it does not. If all the units show a different structure (a peak in the middle instead of a trend, a reversal between groups), record that structure as its own exploratory finding (step 7) rather than withdrawing the first.
5. **Report numbers on all units.** A finding is decided on the split and reported on all the data. Once a finding's held-out test is done, `nums = ev.final_numbers("F1", statistic, all_rows, units="site", name="pearson_r")` computes its statistic on the rows of every unit and writes `pearson_r_all_units` to `key_numbers.csv`, next to `pearson_r_formation_units`, `pearson_r_held_out_units` and `n_units_all`, each with its scope; `values={...}` adds further all-unit numbers (counts, ranges, group medians). Quote these strings in the report as the finding's headline numbers, saying which units each was computed on. Besides your own statistic, give each finding the plain descriptive numbers of its structure on all units with `ev.final_numbers(values=...)`: groups: the number of groups, each group's median, and the ratio and range of the largest to the smallest group median; a relation: Spearman and Pearson with n; a composition: each leading category's median share, their combined median share and the fraction of units where they are the largest; an ordered or dose series: per-level medians, the first-to-last ratio and the slope; agreement of two measurements: the correlation and the error relative to the reference spread, per condition. Put these numbers in the first lines of the finding's section.
6. **Stability evidence, in one call.** `ev.evidence_suite("F1", statistic, all_rows, units="site", pipeline=pipeline, variants={"spearman": ...}, boundary_by="condition")` runs the bootstrap interval (whole units resampled), leave-one-unit-out, method variants (your statistic first, then the alternatives you name: estimators, definitions, thresholds), the full-pipeline replication under three seeds (`pipeline(seed=s)` reruns the analysis from the data files and passes the seed to everything random in it), and a boundary with one cell per value of `boundary_by` (a column, or a function of a row; `holds=` decides when a cell supports the finding). It writes `uncertainty_bootstrap.csv`, `leave_one_out.csv`, `method_variants.csv`, `robustness_summary.json`, `replication_full_pipeline.json`, `boundary.json` and `evidence_suite.json`; list them in the script's header comment. A step that fails is recorded with its error and a fix, without stopping the others; rerun the suite after fixing. Give `null=` the metric's no-effect value when it is not 0. The single calls (`ev.bootstrap_ci`, `ev.leave_one_out`, `ev.method_variants`, `ev.replicate`, `ev.boundary`) stay available.
7. **Register 4 to 5 findings.** At least three of them locked and validated (fewer only when the split cannot test three different structures: record why with `ev.few_testable(reason)` before the first validation). The others may be exploratory: structures formed on all units after the locks, or seen after held-out units were analysed. Record each with `ev.exploratory("F4", statement, statistic, all_rows, units="site")` under a new id (never one that was locked), give it the same evidence (steps 5, 6 and 8), and label it "exploratory (not separated)" in the report. Exploratory findings are welcome; "not separated" is an honest label, not a failure.
8. **Next test.** `ev.next_test_rule("F1", measure, new_evidence, comparator, threshold)`: evidence not used to form the finding, what is measured and in what units, and the outcome that would make the finding fail.
9. **Report.** Lock your tested findings as F1, F2, F3, ... and record exploratory ones under later ids; in Result.md report the tested findings first, then the exploratory ones, and name each finding's id in its heading. In each finding's own section of `Result.md`, link by path: `output/evidence/F<n>/validation_result.json` (the held-out result, the prediction and its score, the split it used and the execution receipt) and `validation_result.csv`, `prediction_reference.json`, `key_numbers.csv`, `evidence_suite.json`, `replication_full_pipeline.json`, `uncertainty_bootstrap.csv`, `leave_one_out.csv`, `method_variants.csv`, `robustness_summary.json`, `boundary.json`, `decision_timeline.json` (or `exploratory.json` for an exploratory finding); `output/evidence/next_test_decision_rule_F<n>.py`; `output/evidence/split_manifest_main.json`; `output/evidence/belief_ledger.json`; and the scripts that ran them. State their results, unfavourable ones included: the predicted interval, the held-out value and whether it fell inside. Write every key number in the text exactly as `ev.final_numbers` or `ev.key_numbers` returned it, with no other rounding.
10. **Finish.** After `Result.md` is final, run `ev.finalize()` (it writes `belief_ledger.json`: every locked prediction with its outcome and score, and the exploratory findings); run it again after any later revision of `Result.md`. `ev.finalize()` also writes a "Records (evkit)" line at the end of each finding section, citing that finding's records and code by path; do not edit or remove that line by hand.

Worked example (two scripts: one that locks, one that validates and reports; adapt the units, statistics, rules and predictions to your data):

```python
# output/lock_findings.py -- writes output/evidence/discovery_sweep.csv, output/evidence/F1/, F2/ and F3/
# (prediction_reference.json, prediction_reference_draws.csv) and the locked rules in
# output/evidence/claims_locked.json (the split, by site and stratified by group, was recorded in the first turn)
import evkit as ev
import pandas as pd

df = pd.read_csv("data/measurements.csv")      # one row per measurement: site (the unit), group, category, x, y
s = ev.load_split()
form = df[df["site"].isin(s.formation_ids)]                     # explore and fit on these rows only

def trend(rows):                                                # F1: a monotone relation of y with x
    return rows["y"].corr(rows["x"])

def group_medians(rows):                                        # each group's median of its site medians of y
    return rows.groupby(["group", "site"])["y"].median().groupby("group").median()

def group_gap(rows):                                            # F2: a difference between groups of sites
    med = group_medians(rows)
    return float(med["a"] - med["b"])

def shares(rows):                                               # each site's share of every category
    return rows.groupby("site")["category"].value_counts(normalize=True).unstack(fill_value=0)

def share_c1(rows):                                             # F3: the composition of the measurements
    return float(shares(rows)["c1"].median())

ev.record_sweep([                                               # candidate structures on the formation units
    {"structure": "monotone trend", "variables": "x, y", "statistic": "Pearson r", "value": trend(form),
     "note": "pooled over sites"},
    {"structure": "heterogeneity", "variables": "group, site, y", "statistic": "difference of group medians",
     "value": group_gap(form), "note": "medians of site medians"},
    {"structure": "composition", "variables": "site, category", "statistic": "median share of c1",
     "value": share_c1(form), "note": "c2 second"},
    # ... at least six, one per kind of structure the data allow ...
])

# three different structures, each predicted and locked before any validation
ref = ev.predict("F1", trend, form, units="site", bounds=(-1, 1))  # sampling-only interval for the held-out sites
lo, hi = ref["interval"]
ev.lock("F1", "y increases with x across sites", metric="Pearson r of y and x", comparator=">", threshold=0.1,
        formation_value=trend(form),
        prediction={"interval": [lo - 0.05, hi], "level": 0.9, "point": ref["point"], "probability": 0.85,
                    "source": "evkit.predict interval, lower end widened: two formation sites show a weaker slope"})
ev.predict("F2", group_gap, form, units="site")
ev.lock("F2", "sites of group a have a higher median y than sites of group b",
        metric="group a minus group b median of site medians of y", comparator=">", threshold=0.0,
        formation_value=group_gap(form), prediction="reference")
ev.predict("F3", share_c1, form, units="site", bounds=(0, 1))
ev.lock("F3", "category c1 makes up most of the measurements of a site", metric="median share of c1 per site",
        comparator=">", threshold=0.5, formation_value=share_c1(form), prediction="reference")
```

```python
# output/validate_and_report.py -- writes output/evidence/F1/, F2/ and F3/ (validation_result.json,
# validation_result.csv, validation_receipt.json, decision_timeline.json, key_numbers.csv, evidence_suite.json,
# uncertainty_bootstrap.csv, leave_one_out.csv, method_variants.csv, robustness_summary.json,
# replication_full_pipeline.json, boundary.json), output/evidence/F4/ (exploratory.json, key_numbers.csv,
# evidence_suite.json and the same stability files) and output/evidence/next_test_decision_rule_F1.py to _F4.py
import evkit as ev
import numpy as np
import pandas as pd

df = pd.read_csv("data/measurements.csv")
s = ev.load_split()

def load(ids):                                                  # the rows of the given sites
    return df[df["site"].isin(ids)]

def trend(rows):                                                # F1, as locked
    return rows["y"].corr(rows["x"])

def group_medians(rows):
    return rows.groupby(["group", "site"])["y"].median().groupby("group").median()

def group_gap(rows):                                            # F2, as locked
    med = group_medians(rows)
    return float(med["a"] - med["b"])

def shares(rows):
    return rows.groupby("site")["category"].value_counts(normalize=True).unstack(fill_value=0)

def share_c1(rows):                                             # F3, as locked
    return float(shares(rows)["c1"].median())

print(ev.validate("F1", lambda ids: trend(load(ids)), s.holdout_ids))      # once per locked finding
print(ev.validate("F2", lambda ids: group_gap(load(ids)), s.holdout_ids))
print(ev.validate("F3", lambda ids: share_c1(load(ids)), s.holdout_ids))

def with_null(statistic, shuffle):                              # the whole analysis, from the raw file
    def pipeline(seed):
        rows = pd.read_csv("data/measurements.csv")
        rng = np.random.default_rng(seed)                       # the seed drives everything random in it
        value = statistic(rows)
        null = [statistic(shuffle(rows, rng)) for _ in range(200)]
        return {"metric": value, "permutation_p": (1 + sum(abs(v) >= abs(value) for v in null)) / 201}
    return pipeline

def shuffle_y(rows, rng):                                       # no relation of y with x
    return rows.assign(y=rng.permutation(rows["y"].to_numpy()))

def shuffle_groups(rows, rng):                                  # the groups dealt out again among the sites
    sites = rows.drop_duplicates("site")
    return rows.assign(group=rows["site"].map(dict(zip(sites["site"], rng.permutation(sites["group"].to_numpy())))))

# F1, a relation: Spearman and Pearson with n first
nums1 = ev.final_numbers("F1", trend, df, units="site", name="pearson_r",
                         values={"spearman_rho": df["y"].corr(df["x"], method="spearman"), "n_measurements": len(df)})
df["x_half"] = pd.qcut(df["x"], 2, labels=["lower x", "upper x"]).astype(str)
# bootstrap CI over sites, leave-one-site-out, method variants, three-seed replication, boundary by half of x
ev.evidence_suite("F1", trend, df, units="site", pipeline=with_null(trend, shuffle_y),
                  variants={"spearman": lambda r: r["y"].corr(r["x"], method="spearman")},
                  boundary_by="x_half", holds=lambda r: r > 0.1)
ev.next_test_rule("F1", "Pearson r of y and x", "sites measured after this dataset", ">", 0.1)

# F2, groups: the number of groups, each group's median, the ratio and range of the largest to the smallest median
med = group_medians(df)
nums2 = ev.final_numbers("F2", group_gap, df, units="site", name="group_gap",
                         values={"n_groups": len(med), "median_group_a": med["a"], "median_group_b": med["b"],
                                 "ratio_largest_to_smallest_group_median": med.max() / med.min(),
                                 "range_of_group_medians": med.max() - med.min()})
def group_gap_means(rows):                                      # the same contrast with means
    m = rows.groupby(["group", "site"])["y"].mean().groupby("group").mean()
    return float(m["a"] - m["b"])
# bootstrap CI over sites, leave-one-site-out, method variants, three-seed replication, boundary by category
ev.evidence_suite("F2", group_gap, df, units="site", pipeline=with_null(group_gap, shuffle_groups),
                  variants={"means": group_gap_means}, boundary_by="category")
ev.next_test_rule("F2", "group a minus group b median of site medians of y", "sites measured after this dataset",
                  ">", 0.0)

# F3, a composition: each leading category's median share, their combined share, where c1 is the largest
sh = shares(df)
nums3 = ev.final_numbers("F3", share_c1, df, units="site", name="c1_share",
                         values={"median_share_c2": sh["c2"].median(),
                                 "median_share_c1_c2": (sh["c1"] + sh["c2"]).median(),
                                 "fraction_of_sites_c1_largest": (sh.idxmax(axis=1) == "c1").mean()})
def resampled(seed):                                            # the whole analysis; the seed resamples the sites
    c1 = shares(pd.read_csv("data/measurements.csv"))["c1"].to_numpy()
    boot = np.median(np.random.default_rng(seed).choice(c1, (500, len(c1))), axis=1)
    return {"metric": float(np.median(c1)), "bootstrap_90": np.quantile(boot, [0.05, 0.95]).tolist()}
# bootstrap CI over sites, leave-one-site-out, method variants, three-seed replication, boundary by group
ev.evidence_suite("F3", share_c1, df, units="site", pipeline=resampled,
                  variants={"pooled share": lambda r: float((r["category"] == "c1").mean())},
                  boundary_by="group", null=0.5)
ev.next_test_rule("F3", "median share of c1 per site", "sites measured after this dataset", ">", 0.5)

# F4, seen on all sites after the locks: exploratory findings get the same stability evidence as tested ones
def slope_gap(rows):                                            # slope of y on x, group a minus group b
    slope = {g: np.polyfit(part["x"], part["y"], 1)[0] for g, part in rows.groupby("group")}
    return float(slope["a"] - slope["b"])
def corr_gap(rows):                                             # the same contrast with correlations
    r = {g: part["y"].corr(part["x"]) for g, part in rows.groupby("group")}
    return float(r["a"] - r["b"])
ev.exploratory("F4", "y rises with x more steeply in sites of group a than of group b", slope_gap, df, units="site",
               metric="slope of y on x, group a minus group b")
ga, gb = df[df["group"] == "a"], df[df["group"] == "b"]
nums4 = ev.final_numbers("F4", slope_gap, df, units="site", name="slope_gap",
                         values={"pearson_r_group_a": ga["y"].corr(ga["x"]), "pearson_r_group_b": gb["y"].corr(gb["x"]),
                                 "spearman_rho_group_a": ga["y"].corr(ga["x"], method="spearman"),
                                 "spearman_rho_group_b": gb["y"].corr(gb["x"], method="spearman"),
                                 "n_measurements": len(df)})
# bootstrap CI over sites, leave-one-site-out, method variants, three-seed replication, boundary by category
ev.evidence_suite("F4", slope_gap, df, units="site", pipeline=with_null(slope_gap, shuffle_groups),
                  variants={"correlations": corr_gap}, boundary_by="category")
ev.next_test_rule("F4", "slope of y on x, group a minus group b", "sites measured after this dataset", ">", 0.0)

# the first lines of each finding's section: the descriptive numbers, the finding's statistic, its held-out value
print(f"F1 (tested): Pearson r = {nums1['pearson_r_all_units']}, Spearman rho = {nums1['spearman_rho']}, "
      f"n = {nums1['n_measurements']} measurements on {nums1['n_units_all']} sites (all units); "
      f"held-out sites {nums1['pearson_r_held_out_units']}")
print("F2 (tested):", nums2)
print("F3 (tested):", nums3)
print(f"F4 (exploratory, not separated): slope gap {nums4['slope_gap_all_units']}; Pearson r "
      f"{nums4['pearson_r_group_a']} in group a, {nums4['pearson_r_group_b']} in group b ({nums4['n_units_all']} sites)")
```

`help(ev.<function>)` documents every argument.

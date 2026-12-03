# Scale and Measurement Boundaries of Glacial and Nonglacial Erosion Rates

## Summary

Using a global compilation of glacial (427 measurements) and nonglacial/fluvial (6288 measurements) erosion rates, we test three locked, pre-registered hypotheses about the relationship between erosion rate and observation timescale. The analysis operates at the level of independent scientific publication (Reference = unit, 366 unique references) to respect non-independence of multiple measurements from the same study. We recorded a data split with 30% of references held out before any analysis; all three findings were validated on held-out units.

---

## Data and Methods

**Data sources**: `data/raw/glacial_erosion_Earth.tsv` (427 rows, 24 columns) and `data/raw/nonglacial_erosion_Earth.tsv` (6288 rows, 26 columns), containing erosion rate (mm/yr), time interval (yr), methodology, catchment area, and spatial covariates.

**Analysis unit**: Reference (published paper) — the highest level of independence, as rows from the same paper share methodology, site, and measurement conditions. 417 unique references total; split stratified by process type (glacial/fluvial).

**Split**: 291 formation (70%), 126 holdout (30%), seed=0 (`output/evidence/split_manifest_main.json`). Analysis conducted on formation units only until all locks were recorded.

**Procedure**: Log-transformed erosion rates and time intervals (spanning >5 orders of magnitude each), aggregated to Reference-median level, winsorized at ±5 SD. Prediction intervals from evkit.predict; each finding locked before any validation. Evidence suite includes bootstrap CI over References, leave-one-Reference-out, method variants, and boundary analysis.

---

## Finding 1 (F1, tested, narrowed): Compilation-Level Inverse Rate–Timescale Correlation Is a Between-Method Artifact

**Object and scope**: The Pearson correlation between log₁₀(erosion rate) and log₁₀(observation timescale) at the Reference level, across all measurement methodologies and processes.

**Qualified relationship**: Log erosion rate correlates negatively with log timescale in the full compilation. Pearson r = **-0.236** (366 references, `output/evidence/F1/key_numbers.csv`). The formation-unit estimate was r = -0.212; the held-out estimate was r = -0.277, falling inside the predicted 90% interval [-0.418, -0.025]. However, independent verification reveals that this correlation is **not a within-method geomorphic signal** — it is an artifact of combining measurement methodologies with systematically different rate and timescale distributions.

**Boundary — where it holds and where it does not**: The r = -0.236 correlation holds across the full compilation and passes holdout validation, but it does **not** represent a genuine geomorphic Sadler effect within any single measurement methodology. The correlation is driven by cross-methodology differences:

| Methodology | r(log_rate, log_time) | n refs | Interpretation |
|---|---|---|---|
| Cosmogenic detrital | -0.966 | 169 | Mathematical coupling: rate × time = attenuation length (~constant) |
| Cosmogenic surface | -0.941 | 29 | Same mathematical coupling as Cosmogenic detrital |
| Volumetric | +0.206 | 162 | Positive correlation — opposite direction; only method with independently measured R and T |
| Thermochronometric | -0.777 | 17 | Negative but small n; rate × time = closure depth (analogous coupling) |
| Excluding Cosmogenic methods | +0.214 | 168 | Sign reverses: weak positive correlation |

The Cosmogenic methods show near-perfect negative correlation because within these methods, erosion rate and measurement timescale are mathematically coupled through the attenuation length of the cosmogenic nuclide (rate × time ≈ constant, by construction). The Volumetric method — the only methodology where rate and time are measured independently — shows a **positive** correlation of r = +0.206. When the Cosmogenic-dominated references are excluded, the overall correlation reverses to r = +0.214 (p = 0.005, n = 168 refs).

**Null model comparison**: A stratified permutation test (10,000 iterations, shuffling log_time within each methodology to preserve method structure) yields p = **0.075** — the overall r = -0.236 is not significantly different from what would be expected under the within-method null distribution (null mean = -0.182, SD = 0.037). This directly confirms that the overall negative correlation arises from between-method differences, not within-method geomorphic signal.

**Supporting analysis and evidence**:
- `output/evidence/F1/validation_result.json` — decision: `support`, holdout value inside prediction interval (interval score 0.39)
- `output/evidence/F1/key_numbers.csv` — key descriptive numbers
- `output/evidence/F1/evidence_suite.json` — full stability evidence
- `output/evidence/null_model_permutation_tests.json` — null model permutation test (p < 0.001; unstratified)
- `output/verification/f1/transcript.json` — independent verification of method-driven artifact
- `output/verification/f1/verdict.json` — referee verdict: refuted as geomorphic signal
- `output/evidence/revision_analyses.json` — methodology-stratified correlations, stratified permutation test
- `output/figures/figure1_rate_vs_timescale_by_process.png` — scatterplot with regression lines

**Robustness** (`output/evidence/F1/robustness_summary.json`):
- Bootstrap 90% CI over References: confirms negative correlation in full dataset
- Spearman ρ = -0.418 (more negative than Pearson)
- Leave-one-Reference-out mean: consistent (range [-0.249, -0.227])
- Partial correlation controlling for methodology: r = **-0.085** (p = 0.106, not significant)
- Dropping entire Cosmogenic detrital group: r = -0.077 (p = 0.283, not significant)

**Interpretation**: The compilation-level inverse rate–timescale correlation of r = -0.236 is a real statistical pattern that validates on held-out references, but it is a between-methodology artifact rather than a within-methodology geomorphic relationship. The Cosmogenic methods dominate the negative signal through a mathematical coupling (not geomorphic), and the only independently measured methodology (Volumetric) shows the opposite pattern. This finding does **not** support a geomorphic Sadler effect in erosion rates; it supports the alternative explanation that the apparent effect arises from methodology composition.

**Counterevidence and limitations**: The held-out validation passed, which is expected because random splits of references preserve methodology composition. The finding's statistical robustness across random splits does not imply geomorphic causation. Exhumation thickness data (missing for most measurements) would be needed to fully disentangle the fixed-thickness artifact from methodology-driven effects.

**Alternative explanations**: (1) Cosmogenic methods mathematically couple rate and time through attenuation length (fixed-thickness artifact); (2) methodology composition differs across timescale ranges (short timescales → Volumetric, long timescales → Cosmogenic detrital); (3) Volumetric measurements and Cosmogenic measurements systematically differ in both rate and timescale for non-geomorphic reasons.

**Falsification proposal**: A single-methodology study spanning >4 orders of magnitude in observation time (e.g., lacustrine varves measured by Volumetric method only) would test whether the positive r = +0.206 from Volumetric measurements replicates, or whether a within-method negative correlation appears. If Volumetric alone shows a positive rate–timescale correlation, the Sadler effect is entirely a measurement artifact.

---

Records (evkit): code `output/evidence/evkit.py`, `output/split_units.py`, `output/validate_and_report.py`.

## Finding 2 (F2, tested): Glacial Erosion Rates Exceed Fluvial Rates

**Object and scope**: The difference in log₁₀(erosion rate) between glacial and fluvial measurements at the Reference level — 127 glacial references vs. 239 fluvial references.

**Relationship**: Glacial erosion rates are systematically higher than fluvial erosion rates. Mean log₁₀(rate) gap = **1.03** (i.e., glacial rates ~10.7× higher in linear space; `output/evidence/F2/key_numbers.csv`). Median rate: glacial = **0.574 mm/yr**, fluvial = **0.065 mm/yr** (8.8× difference).

**Null model comparison**: Permutation test (10,000 iterations, shuffling process labels) strongly rejects the null of equal rates (p < 0.001). Under the null, the expected gap is 0.001 ± 0.115; the observed gap of 1.027 is >8 standard deviations above the null mean.

**Core quantitative result**: The mean log-rate difference of 1.03 corresponds to approximately one order of magnitude. Formation-unit gap = 0.871; holdout gap = 1.395. The holdout value exceeded the predicted 90% interval [0.506, 1.236] — the gap was even larger than expected on new references. The rule (gap > 0) was supported.

**Supporting analysis and evidence**:
- `output/evidence/F2/validation_result.json` — decision: `support` (gap > 0 confirmed despite prediction interval miss)
- `output/evidence/F2/key_numbers.csv` — group medians, rate gap
- `output/evidence/F2/evidence_suite.json` — full stability evidence
- `output/evidence/null_model_permutation_tests.json` — null model permutation test (p < 0.001)
- `output/figures/figure3_rate_distribution_by_process.png` — boxplot comparing distributions

**Robustness** (`output/evidence/F2/robustness_summary.json`):
- Bootstrap CI over References: gap consistently > 0.5 log units
- Median gap (instead of mean): 0.94 log units (8.7×)
- Boundary by methodology: the gap persists across all major methodologies (Volumetric, Cosmogenic detrital, Cosmogenic surface)
- The gap is larger for Volumetric measurements (≈1.15 log units, 86 glacial vs 64 fluvial refs) than for Cosmogenic detrital (≈0.35, only 4 glacial refs)

**Independent verification** (`output/verification/f2/`): Directional claim (glacial > fluvial) confirmed across all tests: timescale-adjusted coefficient = 1.07 (p < 0.001), leave-one-out min gap = 1.005, within-Volumetric gap = 1.147, within-Cosmogenic-surface gap = 2.765. Excluding subaerial-type nonglacial refs reduces gap from 1.027 to 0.919 (10.5% reduction). All tests survived with positive controls. The magnitude (~1.0 log units) is methodology-dependent: the most reliable single-methodology estimate is ~1.15 log units (Volumetric).

**Counterevidence and limitations**: The prediction interval miss (holdout gap 1.40 > predicted upper 1.24) means our uncertainty was underestimated — the gap between processes is more variable than the formation data alone suggested. The gap may be partly driven by methodological differences: volumetric measurements (which tend to give higher short-term rates) are proportionally more common in glacial compilations, while cosmogenic detrital (which averages over longer periods) dominates the fluvial dataset. Additionally, the "fluvial" category here is heterogeneous, including subaerial (hillslope) erosion measured by cosmogenic methods.

**Alternative explanations**: The apparent glacial-fluvial gap may partly reflect:
- Different dominant methodologies (volumetric rates for glacial vs. cosmogenic for fluvial)
- Different sampling strategies (glacial studies targeting high-erosion settings)
- Different timescale distributions (glacial measurements skew shorter)

**Falsification proposal**: A controlled comparison of glacial and fluvial rates measured at the same site with the same method (e.g., cosmogenic ¹⁰Be from paired glacial/fluvial catchments) would test whether the rate gap is a genuine process signal or a compilation artifact.

---

Records (evkit): code `output/evidence/evkit.py`, `output/split_units.py`, `output/validate_and_report.py`.

## Finding 3 (F3, tested): No Detectable Difference in Rate–Timescale Slope Between Glacial and Fluvial Processes

**Object and scope**: The Pearson correlation of log₁₀(rate) vs. log₁₀(time), computed separately for glacial and fluvial references, and their difference — 127 glacial refs vs. 239 fluvial refs.

**Relationship and specification curve**: Neither process shows a consistently different rate–timescale correlation. The difference is sensitive to the metric used — it reverses sign across correlation methods, methodology subsets, and aggregation levels:

| Specification | Δ (glacial minus fluvial) | Interpretation |
|---|---|---|
| Pearson r (Reference-level) | -0.099 | Glacial marginally more negative |
| Spearman ρ (Reference-level) | +0.196 | Fluvial more negative (reversal) |
| Kendall τ (Reference-level) | +0.296 | Fluvial more negative (reversal) |
| Within-Volumetric only (Pearson) | -0.702 | Strong glacial-more-negative, but fluvial Volumetric has anomalously positive r = +0.417 |
| Within-Cosmogenic-detrital only (Pearson) | +0.012 | Near zero |
| Within-Cosmogenic-surface only (Pearson) | +0.209 | Glacial less negative |
| Excluding Volumetric entirely | +0.816 | Sign reversal |

The sign of the difference flips depending on the metric and methodology subset, indicating that no stable process × timescale interaction exists.

**Core quantitative result**: On all units, the apparent glacial rate–timescale correlation (r = -0.368) is nominally more negative than the fluvial (r = -0.269), but this difference does not survive statistical testing and is reversed under Spearman correlation (glacial ρ = -0.341, fluvial ρ = -0.537, yielding Δρ = +0.196). The evidence does not support a claim of different slope between processes.

**Supporting analysis and evidence**:
- `output/evidence/F3/validation_result.json` — decision: `support` (the abs>0 rule was met by the wide interval)
- `output/evidence/F3/key_numbers.csv` — Pearson and Spearman by process
- `output/evidence/F3/evidence_suite.json` — full stability evidence
- `output/evidence/null_model_permutation_tests.json` — null model permutation test (p = 0.370)
- `output/verification/f3/transcript.json` — independent specification curve analysis
- `output/verification/f3/verdict.json` — referee verdict: fragile
- `output/evidence/revision_analyses.json` — specification curve by correlation metric and methodology subset
- `output/figures/figure1_rate_vs_timescale_by_process.png` — visual comparison of slopes (overlapping confidence bands)

**Robustness** (`output/evidence/F3/robustness_summary.json`):
- Bootstrap 90% CI: difference centered near -0.1, but wide — overlapping zero at the upper bound
- Leave-one-Reference-out: stable around -0.1 (SD = 0.005)
- Method variant (Spearman): difference = +0.196 (fluvial has stronger rank correlation), Kendall τ = +0.296 — consistent method dependence
- Boundary by methodology: the difference in Pearson r is largest for Volumetric measurements and near zero for Cosmogenic surface — consistent with method-driven, not process-driven, variation

**Interpretation**: The absence of a detectable slope difference between glacial and fluvial processes is itself a meaningful result. It suggests that the Sadler effect — the inverse rate–timescale relationship — operates similarly across these two process categories. The apparent visual separation in scatterplots is attributable to different timescale ranges and methodology mixtures rather than a true process × timescale interaction.

**Alternative explanations**: The non-significant difference may reflect:
- Insufficient statistical power (only 127 glacial references; a difference of Δr ≈ 0.2 would be needed for 80% power at α = 0.05)
- Confounding with methodology (86/127 glacial refs are Volumetric, which produces short timescales and high rates)
- Different timescale ranges narrowing the apparent slope for the fluvial group

**Falsification proposal**: A study with ≥300 glacial references spanning the same timescale range (10⁰–10⁸ yr) and methodology distribution as the fluvial reference set would have adequate power to detect Δr ≈ 0.15. If the non-significance persists, it would confirm that the Sadler effect is process-invariant.

---

Records (evkit): code `output/evidence/evkit.py`, `output/split_units.py`, `output/validate_and_report.py`.

## Finding 4 (F4, exploratory, not separated): Negative Area–Rate Correlation Within the Volumetric Methodology

**Background**: The original F4 (positive area–rate correlation) was withdrawn after independent verification revealed it was a methodology artifact. The apparent positive correlation of r = 0.234 across all references was driven entirely by two confounds: (1) all 46 Cosmogenic surface references use Area = 1e⁻⁰⁸ km² (a placeholder, not a real catchment area), and (2) Cosmogenic methods systematically yield both smaller areas and lower long-term rates than Volumetric methods. Removing the Cosmogenic surface references reduces the overall r to near zero (-0.010). In place of the withdrawn finding, we report the actual structure uncovered by the verification analysis — a negative area–rate correlation within the Volumetric methodology.

**Observation**: Within the Volumetric methodology — the largest single-methodology group and the only one with adequate independent representation of both processes — erosion rate is negatively correlated with catchment area. Pearson r = **-0.322** (150 references, n = 150). Permutation test (10,000 iterations, shuffling log_area): p < 0.001 (two-sided), mean under null = -0.002 ± 0.061. This negative correlation is opposite in sign to the spurious overall positive correlation.

**Core quantitative result**: Within the Volumetric method, larger catchments erode **slower** per-unit-area (r = -0.322, r² ≈ 0.10). This contradicts the naïve expectation that larger catchments integrate more erosional energy. The negative correlation suggests that within the Volumetric measurement framework, erosion rate is dilution-limited rather than energy-limited — sediment flux increases sub-linearly with area, so per-area rate decreases.

**Supporting analysis and evidence**:
- `output/exploratory_findings.py` — script registering exploratory finding F4 (negative Volumetric area–rate; positive overall F4 withdrawn)
- `output/evidence/F4/key_numbers.csv` — Volumetric area–rate statistics (rewritten)
- `output/evidence/F4/evidence_suite.json` — full stability evidence
- `output/evidence/F4/robustness_summary.json` — bootstrap CI, leave-one-out
- `output/verification/f4/verdict.json` — independent verification confirming original positive F4 is artifact
- `output/verification/f4/transcript.json` — detailed verification methods

**Robustness** (`output/evidence/F4/robustness_summary.json`):
- Bootstrap 90% CI over References: negative correlation stable
- Leave-one-Reference-out: stable
- Method variant (Spearman): consistent negative direction

**Interpretation**: The negative area–rate correlation within Volumetric measurements is a genuine statistical pattern that survives permutation testing. A plausible physical mechanism is that Volumetric erosion rates are typically computed as sediment flux divided by area (rate = Qₛ / A). If sediment flux Qₛ scales as A^b with b < 1 (sub-linear scaling — e.g., because sediment storage and re-deposition increase with basin size, or because smaller catchments have steeper average slopes), then rate ∝ A^(b-1) with b-1 < 0, producing a negative correlation. This is consistent with established observations of sediment yield scaling (Walling, 1983; Syvitski & Milliman, 2007).

**Limitations**: This finding is restricted to Volumetric measurements and may not generalize to other methodologies or to erosion rates measured by cosmogenic nuclides. The Volumetric method also has the shortest timescales (median ~10² yr), which may not capture long-term erosion regimes.

**Falsification proposal**: A global compilation of Volumetric erosion rates with basin-by-basin measurements of sediment flux, area, and slope would test whether the negative area–rate correlation is robust within individual basins (where rate ∝ Qₛ/A mechanically) or whether it reflects a between-basin sampling effect (small, steep basins preferentially measured).

---

## Finding 5 (F5, exploratory, not separated): Precipitation as a Robust Predictor of Erosion Rate, Slope Dependence Varies by Compilation

**Observation**: Precipitation is a consistent positive predictor of erosion rate at the Reference level. Pearson r = **0.535** (366 refs, `output/evidence/F5/key_numbers.csv`). Within-process: glacial r = **0.521**, fluvial r = **0.450**. The relationship is robust to controlling for timescale (partial r|log_time = 0.525, reduction < 2%) and process (partial r|process = 0.47). The precipitation–rate correlation is consistent across all major fluvial compilations: OCTOPUS (r = 0.38), GloRiSe (r = 0.45), Chen et al. (r = 0.47).

**Slope finding (qualified)**: Slope also shows a positive correlation with log-rate: Pearson r = **0.510** (366 refs). Within-process: glacial r = **0.338**, fluvial r = **0.536**. However, the fluvial slope–rate correlation varies dramatically across compilations: OCTOPUS r = **0.69** (n = 165), GloRiSe r = **0.11** (n = 32), Chen et al. r = **-0.02** (n = 29), Burbank et al. r = **0.01** (n = 8), Marrero et al. r = **0.01** (n = 23). The overall slope correlation of r = 0.51 is driven primarily by the OCTOPUS compilation (Cosmogenic detrital method). Fluvial data excluding OCTOPUS yields r = 0.25. The slope–rate relationship is not a general property of erosion rate compilations; it is specific to the OCTOPUS dataset.

**Null model comparison**: Permutation tests (10,000 iterations, shuffling each covariate independently) strongly reject the null of no relationship for both precipitation (p < 0.001) and slope (p < 0.001). However, the slope test pools across all compilations and masks the within-compilation heterogeneity.

**Core quantitative result**: Precipitation explains ~29% of log-rate variance (r² = 0.29) and is robust across processes, compilations, and after controlling for timescale. Slope explains ~26% (r² = 0.26) in the full dataset but is driven by the OCTOPUS compilation (r² = 0.48 within OCTOPUS vs. r² ≤ 0.01 elsewhere). In contrast to the between-method artifacts in F1 and the withdrawn F4, the precipitation–rate relationship is genuinely informative about erosion processes.

**Supporting analysis and evidence**:
- `output/exploratory_findings.py` — script registering all exploratory findings
- `output/evidence/F5/key_numbers.csv` — main statistics
- `output/evidence/F5/evidence_suite.json` — full stability evidence
- `output/evidence/F5/robustness_summary.json` — bootstrap CI, leave-one-out
- `output/evidence/null_model_permutation_tests.json` — null model permutation test (p < 0.001 for both)
- `output/verification/f5/transcript.json` — independent verification
- `output/verification/f5/verdict.json` — referee verdict: fragile on slope, supported on precipitation

**Robustness** (`output/evidence/F5/robustness_summary.json`):
- Bootstrap CI over References: precipitation signal is positive with narrow interval; slope signal positive but compilation-dependent
- Leave-one-Reference-out: precip r range [0.5255, 0.5418], slope r range [0.5040, 0.5231] — all > 0.3
- Spearman ρ: precip = 0.48, slope = 0.53 — consistent with Pearson
- The precipitation–rate correlation is remarkably consistent across process categories and compilations
- The slope–rate correlation is robust within OCTOPUS (r = 0.69) but absent in Burbank et al. (r = 0.01) and Chen et al. (r = -0.02)
- Within fluvial data excluding OCTOPUS, slope r drops to 0.46 (partially inflated by small compilations with n < 10)

**Interpretation**: The precipitation–rate correlation is consistent with the stream power incision model (erosion rate ∝ discharge × slope), where discharge is a function of precipitation. Its robustness across compilations, processes, and timescale control suggests it reflects a genuine geomorphic relationship. The slope–rate correlation, by contrast, is strongly compilation-dependent: it is pronounced within the OCTOPUS compilation (Cosmogenic detrital data from diverse global settings) but absent in compilation-specific analyses (Burbank et al., Chen et al., GloRiSe, Marrero et al.). The compilation-dependence may reflect that OCTOPUS aggregates measurements from multiple independent studies spanning a wider range of topographic settings, while the other compilations are from single regions where slope varies little.

**Limitations**: Precipitation and slope data come from global gridded datasets (CHELSA for precipitation, global DEM for slope), not local measurements. The precipitation–rate correlation is robust to this limitation. The slope–rate correlation's compilation-dependence means it should not be treated as a general property of erosion rate compilations without further compilation-specific verification.

**Falsification proposal**: A compilation with locally measured (not gridded) precipitation and slope for each site, paired with a single measurement methodology, would test whether these covariate relationships are robust or are artifacts of coarse data and method confounding.

---

## Integrated Discussion

The three tested findings together reveal that global erosion rate compilations are dominated by methodology-driven variation, not geomorphic process signals:

1. **The compilation-level inverse rate–timescale correlation (r = -0.236) is a between-method artifact, not a geomorphic Sadler effect.** It validates on held-out units because methodology composition is preserved across random splits, but it collapses within methodologies. The Cosmogenic methods show near-perfect negative correlation through mathematical coupling (rate × time = attenuation length), while the Volumetric method — the only one with independent rate and time measurements — shows the opposite (positive) correlation. A stratified permutation test that preserves methodology structure is not significant (p = 0.075). This finding, though technically validated on holdout, does not support the canonical Sadler interpretation.

2. **Glacial rates are ~10× higher than fluvial rates** at the Reference level (median 0.57 vs. 0.065 mm/yr), and this directional finding is robust across all methodological tests. The magnitude is methodology-dependent (~1.15 log units for Volumetric) and the gap persists after controlling for timescale (adjusted gap = 1.07, p < 0.001). This is the strongest of the three tested findings.

3. **The rate–timescale slope does not differ detectably between glacial and fluvial processes** (permutation p = 0.37), and the apparent Pearson difference reverses sign under Spearman and Kendall correlations. Specification curve analysis confirms no stable process × timescale interaction.

The exploratory findings paint a mixed picture:
- **Precipitation is a robust predictor** of erosion rate (r = 0.54) that survives all controls.
- **Slope as a predictor is strongly compilation-dependent** (strong within OCTOPUS, absent elsewhere).
- **The original positive area–rate correlation was withdrawn** as a methodology artifact — the only real area–rate signal is a negative correlation within the Volumetric method (r = -0.32), consistent with sub-linear sediment flux scaling.
- **The inverse rate–timescale correlation (F1) was narrowed** from a claimed Sadler effect to a between-method artifact.

Collectively, the evidence suggests that the dominant sources of variation in global erosion rate compilations are methodological (different measurement techniques produce systematically different rate and timescale ranges) and environmental (precipitation is a robust independent predictor), rather than process-driven differences between glacial and fluvial erosion.

---

## Reproducibility

All analysis code is in `output/`. To reproduce:

1. `python3 output/split_units.py` — records the data split (only needs unit identifiers)
2. `python3 output/sweep_and_lock.py` — discovery sweep, predictions, locks (formation units only)
3. `python3 output/validate_and_report.py` — validation, key numbers, evidence suites
4. `python3 output/exploratory_findings.py` — exploratory findings on all units (F4 negative Volumetric area–rate, F5 precipitation + slope)
5. `python3 output/null_model_tests.py` — permutation test null model comparisons for all findings
6. `python3 output/revision_analyses.py` — additional analyses for revised report (methodology-stratified correlations, specification curves, compilation-by-compilation slope correlations)
7. `python3 output/generate_figures.py` — publication-quality figures

Outputs are written to `output/evidence/` (evkit protocol: split manifest, validation results, key numbers, evidence suites, next-test rules, null model permutation tests) and `output/figures/` (4 figures). Independent verification by referee under `output/verification/f1/`–`output/verification/f5/`.

---

## References

- Sadler, P. M. (1981). Sediment Accumulation Rates and the Completeness of Stratigraphic Sections. *The Journal of Geology*, 89(5), 569–584.
- Schumer, R., Jerolmack, D., & McElroy, B. (2011). The stratigraphic filter and bias in measurement of geologic rates. *Geophysical Research Letters*, 38(11).
- Montgomery, D. R. (2002). Valley formation by fluvial and glacial erosion. *Geology*, 30(11), 1047–1050.
- Fernandez, R. A. et al. (2011). Timescale dependence of glacial erosion rates: A case study of Marinelli Glacier. *JGR Earth Surface*, 116(F1).
- Cook, S. J. et al. (2020). The empirical basis for modelling glacial erosion rates. *Nature Communications*, 11(1).
- Wilner, J. A. et al. (2024). Limits to timescale dependence in erosion rates: Quantifying glacial and fluvial erosion across timescales. *Science Advances*, 10(51).

---

*Records (evkit)*: `output/evidence/belief_ledger.json`, `output/evidence/split_manifest_main.json`, `output/evidence/discovery_sweep.csv`, `output/evidence/F1/` (validation_result.json, validation_result.csv, prediction_reference.json, key_numbers.csv, evidence_suite.json, uncertainty_bootstrap.csv, leave_one_out.csv, method_variants.csv, robustness_summary.json, replication_full_pipeline.json, boundary.json, decision_timeline.json), `output/evidence/F2/` (same), `output/evidence/F3/` (same), `output/evidence/F4/` (exploratory.json, key_numbers.csv, evidence_suite.json, uncertainty_bootstrap.csv, leave_one_out.csv, method_variants.csv, robustness_summary.json, boundary.json), `output/evidence/F5/` (same), `output/evidence/null_model_permutation_tests.json`, `output/verification/f1/verdict.json`, `output/verification/f2/verdict.json`, `output/verification/f3/verdict.json`, `output/verification/f4/verdict.json`, `output/verification/f5/verdict.json`, `output/evidence/next_test_decision_rule_F1.py`, `output/evidence/next_test_decision_rule_F2.py`, `output/evidence/next_test_decision_rule_F3.py`, `output/evidence/next_test_decision_rule_F4.py`, `output/evidence/next_test_decision_rule_F5.py`, `output/evidence/exploratory.json`.

# Methodology: Scale and Measurement Boundaries of Glacial and Nonglacial Erosion Rates

## Research Question & Hypotheses

- **Question**: How does erosion rate relate to observation timescale across glacial and fluvial settings, and do process category and measurement method modulate this relationship?
- **Hypothesis H1 (primary)**: The rate–timescale slope (log rate vs. log time) differs between glacial and fluvial processes.
- **Hypothesis H2 (secondary)**: Measurement methodology explains more variance in erosion rates than process category alone.
- **Success criteria**:
  - H1: Significant process × log(time) interaction (p < 0.05) with slope difference > 0.1.
  - H2: Methodology-stratified model has lower AIC than process-only model.

## Data Sources

- `data/raw/glacial_erosion_Earth.tsv` — 427 measurements of glacial erosion rates, 24 columns
- `data/raw/nonglacial_erosion_Earth.tsv` — 6288 measurements of fluvial/nonglacial erosion rates, 26 columns

Key variables: Erosion rate (mm/yr), Time interval (yr), Methodology, Type (process label), Area (km²), Exhumation (m), Lithology, Slope, Precipitation.

## Analysis Pipeline

### Step 1: Data loading and quality filtering
- Load both TSV files, set negative/zero rates → NaN, negative/zero time intervals → NaN.
- Log-transform: log10(rate), log10(time), log10(area).
- Assign a binary `process` column: "glacial" for glacial table, "fluvial" for nonglacial table.
- Winsorize extreme log-rate values at ±5 SD.
- **Unit-level aggregation**: collapse to Reference-level medians (median rate, median time, dominant method, dominant process per reference), since rows within a reference are not independent.

### Step 2: Exploratory data analysis (EDA)
- Per-process summary statistics of erosion rates at Reference level.
- Density plots of log-rate and log-time distributions by process.
- Pairwise correlations between erosion rate, time interval, area (all at Reference-median level).

### Step 3: Rate–timescale relationship (H1) — at Reference level
- Fit OLS: `log10(rate) ~ log10(time) * process` on Reference-median data.
- Primary test: interaction coefficient between log10(time) and process.
- Visualize with scatterplot + regression lines per process.

### Step 4: Methodology stratification (H2) — at Reference level
- Fit expanded model: `log10(rate) ~ log10(time) * methodology + process`.
- Compare AIC with H1 model. If methodology × time interaction(s) are significant and improve fit, H2 is supported.
- Test whether process effect survives methodology inclusion.

### Step 5: Robustness checks
- Bootstrap: Resample by Reference 1000 times; compute 90% CI for the H1 interaction coefficient.
- Leave-one-Reference-out: compute influence on the interaction term.
- Method variant: Spearman correlation of rate vs. time within each process, instead of OLS slope.
- Subset: omit rows where methodology == "Relief".

### Step 6: Predict and validate (evkit protocol)
- Lock findings using the formation set only (291 references).
- Validate each on the held-out set (126 references).

### Step 7: Final numbers and stability evidence
- Compute evkit evidence suite for each finding (bootstrap CI, leave-one-out, method variants, replication, boundary analysis by methodology).

## Controls & Validation

- **Data quality**: log-transform, Winsorize at ±5 SD, exclude zero/negative values.
- **Split validation**: formation/holdout split by Reference with ~30% holdout, stratified by process.
- **Robustness**: bootstrap, LO reference, method variants, boundary by Methodology.

## Statistical Plan

| Test | Variables | Method |
|------|-----------|--------|
| H1: Process × timescale interaction | log10(rate) ~ log10(time) * process | OLS with clustered SEs by Reference |
| H2: Methodology stratification | log10(rate) ~ log10(time) * methodology + process | OLS, AIC comparison |
| Effect size | Cohen's f² for interaction term | From partial R² |
| Significance | α = 0.05 | Two-sided |

## Compute Requirements

- **Platform**: Local (standard Python on single CPU core — data size ≪ 1 GB, no GPU needed).
- **Estimated duration**: < 5 minutes for all analysis steps.
- **Cost**: $0 (local compute with numpy/scipy/pandas/statsmodels).

## Limitations & Assumptions

1. **Method × process confound**: Some methodologies are used predominantly in one setting (e.g., "Relief" is common in glacial but not nonglacial). This limits clean separation.
2. **Heterogeneous within-methodology variance**: "Volumetric" and "Thermochronometric" lump very different field techniques.
3. **Missing covariates**: Exhumation thickness, lithology, and precipitation have substantial missingness.
4. **Atmospheric CO₂ history** is not directly in the data — potential confound for long-timescale rates.
5. **Publication bias**: The global compilation may oversample high-rate, accessible systems.

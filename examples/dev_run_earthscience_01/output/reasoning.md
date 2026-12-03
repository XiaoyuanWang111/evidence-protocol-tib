# Research Deliberation: Erosion Rate–Timescale Relationships

## Knowledge Consolidation

The literature establishes that erosion rates appear to decline with increasing observation timescale (the "Sadler effect"), but the mechanism is debated. The leading hypothesis (Wilner et al., 2024) decomposes this into three biases: measurement thickness bias, erosion-and-redeposition bias, and quiescent-interval sampling bias. Critically, a purely mechanical fixed-thickness artifact would produce rate ~ 1/time even for a constant true erosion rate. The key open question is whether the residual rate-timescale relationship differs between glacial and fluvial processes after accounting for these artifacts, and whether measurement method is the more important stratifying variable.

The data provide: two main erosion tables (glacial = 427 rows, nonglacial = 6288 rows) with shared schema (Erosion rate, Time interval, Methodology, Type, Area, Precipitation, Slope) plus auxiliary tables.

## Knowledge Gaps & Contradictions

- **Gap 1**: The literature contains conflicting claims about whether glaciers or rivers are more effective erosional agents. Montgomery (2002) argues for glacial dominance in alpine settings; Brocklehurst & Whipple (2006) find context dependence.
- **Gap 2**: The extent to which methodology label alone (volumetric vs. thermochronometric vs. cosmogenic vs. relief) explains the rate-timescale relationship, independent of process category, has not been cleanly tested with a global compilation at this scale.
- **Gap 3**: The fixed-thickness measurement artifact (rate = exhumation thickness / time) is mathematically trivial but rarely quantified as a fraction of the total observed rate-timescale slope.

## Candidate Hypotheses

### Hypothesis 1: Inverse rate–timescale relationship is a real geomorphic signal, differing between glacial and fluvial processes
- **H0**: The rate–timescale slope (log rate vs. log time) is the same for glacial and fluvial settings.
- **Required evidence**: Fit log(rate) ~ log(time) separately for glacial and nonglacial subsets; test for interaction.
- **Feasibility**: High. Both datasets have >400 rows each, spread over 4+ orders of magnitude in time.
- **Novelty**: Moderate — the Sadler effect is known, but direct process-level comparison on this combined compilation is limited.
- **If confirmed**: Supports the view that glacial erosion has different scale dependence from fluvial erosion, consistent with different dominant erosion mechanisms (abrasion/quarrying vs. bedload/fluvial incision).
- **If refuted**: The rate-timescale relationship is a general sampling artifact that applies uniformly regardless of process, supporting Sadler's original formulation.

### Hypothesis 2: Measurement method, not process category, is the primary stratifying variable for rate-timescale slopes
- **H0**: After controlling for methodology, process category (glacial vs. fluvial) has no residual effect on the rate–timescale slope.
- **Required evidence**: Fit log(rate) ~ log(time) + methodology + process, with interaction terms.
- **Feasibility**: High. Methodologies shared between datasets include Volumetric, Relief, and some overlapping categories.
- **Novelty**: High — few studies have systematically separated method from process in a global compilation.
- **If confirmed**: Compilations that pool across methodologies may conflate method artifacts with true process differences.
- **If refuted**: Process category genuinely modifies the rate-timescale relationship beyond what methodology label captures.

### Hypothesis 3: A fixed exhumation thickness creates a mechanical 1/time artifact that explains most of the log-log slope at short timescales
- **H0**: The rate–timescale slope is not significantly reduced when controlling for measured exhumation thickness.
- **Required evidence**: Regression of log(rate) ~ log(time) + log(thickness). If the coefficient of log(time) drops substantially toward 0 when log(thickness) is included, the artifact is dominant.
- **Note**: Exhumation thickness data exist in both tables as `Exhumation (m)`, though with high missingness.
- **Feasibility**: Limited by missing thickness data — the `Exhumation (m)` column may have many nulls.

## Structured Deliberation

| Hypothesis | Strengths | Weaknesses | Key Uncertainty | Information Gain |
|------------|-----------|------------|-----------------|-----------------|
| H1: Process × time interaction | Directly addresses research objective; well-powered | Ignores method confounds | Whether process effect survives method stratification | High — directly tests the core question |
| H2: Method as primary stratifier | Accounts for known bias (Fernandez et al.) | Method labels may be heterogeneous | Overlap in methods between glacial/fluvial | High — separates two leading explanations |
| H3: Fixed-thickness artifact | Mechanically testable | High missingness in thickness column | Whether enough rows have thickness data | Medium — clarifies mechanism if data allow |

## Selected Direction

- **Chosen hypotheses**: H1 (primary) and H2 (secondary). H3 as exploratory given data limitations.
- **Rationale**: The research objective explicitly asks to compare "no-stable-relation, smooth scale dependence, method-stratified, and process-category explanations" (ResearchObjective.md). Testing H1 and H2 directly maps to "smooth scale dependence" and "method-stratified" explanations. The "no-stable-relation" explanation is the null (no significant relationship between rate and time). H1 tests whether process category modifies scale dependence; H2 tests whether methodology does.
- **Key risks**: Confounding between method and process (certain methods are preferentially used in certain settings). Uneven sample sizes (nonglacial is 15× larger than glacial). Potential outliers spanning many orders of magnitude.
- **Pre-specified success criteria**: 
  - H1 supported if: log-log slope differs between glacial and nonglacial (interaction p < 0.05), with meaningful effect size (>0.1 difference in log-log slope).
  - H2 supported if: methodology explains more variance than process (smaller AIC for method model), or method × time interaction is significant.
  - If both H1 and H2 are supported, the one with stronger evidence (lower AIC, higher partial R²) is the more dominant stratification.
- **Fallback plan**: If data are too sparse, shift to a simpler descriptive comparison (median rates per timescale bin) and report robustness with bootstrap.

## Data Quality Check Plan (pre-analysis)
Before fitting models, I will:
1. Log-transform both variables (rates span ~5 orders of magnitude).
2. Filter to rows with positive, finite rate and time interval.
3. Check for and Winsorize extreme outliers (beyond ±5 SD in log space).
4. Compute per-Reference medians to respect the unit structure.

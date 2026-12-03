# Research State: Glacial and Nonglacial Erosion Rates — Scale Dependence

## Current Stage
SCOPE

## Research Question
How does erosion rate relate to observation timescale across glacial and nonglacial settings, and how do process category and measurement method modulate this relationship?

## Key Decisions
- SCOPE: Independent analysis unit = Reference (paper), since rows from the same paper are not independent replicates. 417 unique references across both datasets.
- Split recorded in output/split_units.py: 291 formation, 126 holdout (~30%), stratified by Type (glacial=106/46, nonglacial=184/79, both=1/1), seed=0.
- Main analysis files: glacial_erosion_Earth.tsv (427 rows, 24 cols), nonglacial_erosion_Earth.tsv (6288 rows, 26 cols).
- Auxiliary files: lithology_parsed.tsv (229), lithology_parsed_nonglacial.tsv (4900), slope_glacial.tsv (460), slope_nonglacial.tsv (6270), beryllium.tsv (70), prior compilations.

## Experiment Log
| Attempt | Method | Result | Status |

## What Worked
- TBD

## What Didn't Work
- TBD

## Open Questions
- Is erosion rate inversely related to observation timescale (a common claim in geomorphology)?
- Does the rate-timescale slope differ between glacial and fluvial processes?
- Do different measurement methods (volumetric, thermochronometric, cosmogenic, relief) produce systematically different rates or rate-timescale slopes?
- Is there evidence of a fixed-thickness measurement artifact (rate ~ thickness / time) at short timescales?
- How do catchment area, precipitation, and slope modulate rates?

## Artifacts
- literature-review.md: missing (output/)
- reasoning.md: missing (output/)
- methodology.md: missing (output/)
- split_units.py: done (output/split_units.py)
- split: recorded (output/evidence/split_manifest_main.json)

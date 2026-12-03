# Literature Review: Erosion Rate–Timescale Relationships in Glacial and Fluvial Settings

## Summary

The relationship between erosion rate and observation timescale is a well-known phenomenon in geomorphology, often termed the "Sadler effect" after Sadler (1981), who demonstrated that sediment accumulation rates appear to decrease systematically with increasing measurement interval. This review synthesizes findings across four facets: (1) the Sadler effect and its mechanistic drivers, (2) glacial vs. fluvial erosion rate comparisons, (3) measurement method biases, and (4) global compilations of erosion rate data.

The emerging consensus, most recently articulated by Wilner et al. (2024, 2025), is that the apparent inverse rate–timescale relationship in erosion data comprises three separable components: a measurement thickness bias (short-timescale measurements preferentially capture high-rate events), an erosion-and-redeposition bias, and a quiescent-interval sampling bias. When these effects are accounted for, glacial and fluvial erosion rates show different timescale dependencies and absolute magnitudes.

## Key Findings by Facet

### Facet 1: The Sadler Effect and Scale Dependence of Erosion Rates

- **Sadler (1981)** — The foundational paper documenting that sediment accumulation rates in stratigraphic sections are inversely correlated with the length of the measurement interval. This arises from the episodic nature of sedimentation: long intervals average over quiescent periods, while short intervals preferentially sample active deposition. Published in *Journal of Geology*.

- **Schumer, Jerolmack & McElroy (2011)** — Formalized the "stratigraphic filter" concept: the measurement of geologic rates is biased by the incompleteness of the stratigraphic record. Heavy-tailed distributions of event magnitudes produce apparent rate-timescale slopes even when the underlying process is stationary. Published in *Geophysical Research Letters*.

- **Wilner et al. (2024)** — "Limits to timescale dependence in erosion rates: Quantifying glacial and fluvial erosion across timescales." *Science Advances*, 10(51). The most comprehensive recent treatment, presenting a global compilation and numerical experiments showing that the Sadler effect in erosion data comprises three distinct biases: measurement thickness bias, erosion/redeposition bias, and quiescent-interval bias.

### Facet 2: Glacial vs. Fluvial Erosion Rate Comparisons

- **Montgomery (2002)** — "Valley formation by fluvial and glacial erosion." *Geology*, 30(2): 1047–1050. Classic comparison showing that glacial valleys are typically wider and have steeper sidewalls than fluvial valleys, but that the relative efficacy depends on bedrock resistance and erosion timescale.

- **Jansen (2012)** — "Glacial versus fluvial erosion in northern Sweden." *Quaternary International*. Found that glacial erosion rates in Swedish landscapes are highly variable and that fluvial processes dominate in areas of low relief.

- **Brocklehurst & Whipple (2006)** — "Assessing the relative efficiency of fluvial and glacial erosion through simulation of fluvial landscapes." *Geomorphology*. Used numerical models to show that glacial erosion is most effective at high elevations and during glacial maxima, while fluvial erosion dominates during interglacials.

- **Wilner et al. (2025)** — "Global Quantification of Glacial versus Fluvial Erosion Rates: Limits to Timescale Dependence." EGU General Assembly. Directly relevant preprint showing that the global compilation of glacial and fluvial erosion rates reveals different timescale dependencies for the two process categories.

### Facet 3: Measurement Method Biases

- **Fernandez et al. (2011)** — "Timescale dependence of glacial erosion rates: A case study of Marinelli Glacier, southern Patagonia." *JGR Earth Surface*, 116(F1). Detailed case study showing that sediment-derived (volumetric) erosion rates at decadal scales are 1–2 orders of magnitude higher than long-term rates from cosmogenic nuclides, highlighting method-dependent rate estimates.

- **Chen et al. (2021)** — "Global analysis of short- versus long-term drainage basin erosion rates." *Earth Surface Dynamics* (preprint). Compared short-term (suspended sediment) and long-term (cosmogenic radionuclide) erosion rates globally, finding systematic differences that are only partially explained by timescale.

- **Cook et al. (2020)** — "The empirical basis for modelling glacial erosion rates." *Nature Communications*, 11(1). Global compilation of 38 glacial systems showing statistically robust relationships between erosion rates, sliding velocities, and climate, but with strong methodology-dependent variation.

### Facet 4: Data Compilation Structure and Potential Confounds

- The data in this task covers two main erosion tables (glacial and nonglacial) plus auxiliary tables for lithology, slope, and beryllium geochemistry.
- The research objective specifically asks to compare four classes of explanation: no-stable-relation, smooth scale dependence, method-stratified, and process-category explanations.
- Key confounds include: (a) fixed-thickness measurement artifact (rate = measured thickness / time interval, so if thickness is held fixed, rate mechanically scales as 1/time), (b) methodology-label differences (volumetric, thermochronometric, cosmogenic, relief each have different effective averaging windows), (c) spatial scale (catchment area modulates erosion rate via sediment transport capacity).

## Identified Gaps & Opportunities

1. **Separation of Sadler components** — While Wilner et al. (2024) identify three bias components, it remains an open question how strongly each contributes in the specific global dataset used here.

2. **Methodology × process interactions** — Measurement methods are not evenly distributed across glacial and fluvial settings (e.g., thermochronometry is common in glacial settings, sediment loads in fluvial ones). This confound has not been fully resolved.

3. **Fixed-thickness artifact** — The mechanistic coupling between measured exhumation thickness, time interval, and computed rate is well known but rarely quantified with sensitivity analysis across the full dataset.

4. **Covariate controls** — While precipitation, slope, and area are available as covariates, their role in modulating the rate-timescale relationship across process categories is underexplored.

## Complete References

```
@article{sadler1981,
  author = {Sadler, Peter M.},
  title = {Sediment Accumulation Rates and the Completeness of Stratigraphic Sections},
  journal = {The Journal of Geology},
  volume = {89},
  number = {5},
  pages = {569--584},
  year = {1981},
  doi = {10.1086/628623}
}

@article{schumer2011,
  author = {Schumer, Rina and Jerolmack, Douglas and McElroy, Brandon},
  title = {The stratigraphic filter and bias in measurement of geologic rates},
  journal = {Geophysical Research Letters},
  volume = {38},
  number = {11},
  year = {2011},
  doi = {10.1029/2011gl047118}
}

@article{wilner2024,
  author = {Wilner, J. A. and Nordin, B. J. and Getraer, A. and Gregoire, R. M. and Krishna, M. and Li, J. and Pickell, D. J. and Rogers, E. R. and McDannell, K. T. and Palucis, M. C. and Keller, C. B.},
  title = {Limits to timescale dependence in erosion rates: Quantifying glacial and fluvial erosion across timescales},
  journal = {Science Advances},
  volume = {10},
  number = {51},
  year = {2024},
  doi = {10.1126/sciadv.adr2009}
}

@article{fernandez2011,
  author = {Fernandez, Rodrigo A. and Anderson, John B. and Wellner, Julia S. and Hallet, Bernard},
  title = {Timescale dependence of glacial erosion rates: A case study of Marinelli Glacier, Cordillera Darwin, southern Patagonia},
  journal = {Journal of Geophysical Research: Earth Surface},
  volume = {116},
  number = {F1},
  year = {2011},
  doi = {10.1029/2010jf001685}
}

@article{montgomery2002,
  author = {Montgomery, David R.},
  title = {Valley formation by fluvial and glacial erosion},
  journal = {Geology},
  volume = {30},
  number = {11},
  pages = {1047--1050},
  year = {2002},
  doi = {10.1130/0091-7613(2002)030<1047:VFBFAG>2.0.CO;2}
}

@article{chen2021,
  author = {Chen, S.-A. and Michaelides, K. and Singer, M. B. and Richards, D. A.},
  title = {Global analysis of short- versus long-term drainage basin erosion rates},
  journal = {Earth Surface Dynamics (preprint)},
  year = {2021},
  doi = {10.5194/esurf-2021-7}
}

@article{cook2020,
  author = {Cook, S. J. and Swift, D. A. and Kirkbride, M. P. and Knight, P. G. and Waller, R. I.},
  title = {The empirical basis for modelling glacial erosion rates},
  journal = {Nature Communications},
  volume = {11},
  number = {1},
  year = {2020},
  doi = {10.1038/s41467-020-14583-8}
}
```

# output/exploratory_findings.py -- Register exploratory findings F4 and F5 on all units (not separated).
# Does NOT lock or validate; records exploratory findings with evkit.exploratory, final_numbers,
# evidence_suite, and next_test_rule.
import evkit as ev
import numpy as np
import pandas as pd
import warnings

glacial = pd.read_csv("data/raw/glacial_erosion_Earth.tsv", sep="\t")
nonglacial = pd.read_csv("data/raw/nonglacial_erosion_Earth.tsv", sep="\t")
glacial["process"] = "glacial"
nonglacial["process"] = "fluvial"

# ── Data loading (all units) ──────────────────────────────────────────────
keep = ["Reference", "Methodology", "Type", "Erosion rate (mm/yr)",
        "Time interval (yr)", "Area (km2)", "process"]
df = pd.concat([glacial[keep], nonglacial[keep]], ignore_index=True)
df = df[df["Erosion rate (mm/yr)"] > 0]
df = df[df["Time interval (yr)"] > 0]
df = df[df["Area (km2)"] > 0]
df["log_rate"] = np.log10(df["Erosion rate (mm/yr)"])
df["log_time"] = np.log10(df["Time interval (yr)"])
df["log_area"] = np.log10(df["Area (km2)"])
mean_lr = df["log_rate"].mean()
std_lr = df["log_rate"].std()
df["log_rate"] = df["log_rate"].clip(mean_lr - 5 * std_lr, mean_lr + 5 * std_lr)

# ── Reference-level aggregation ──────────────────────────────────────────
def ref_agg(subset):
    rows = []
    for ref, grp in subset.groupby("Reference"):
        rows.append({
            "Reference": ref, "log_rate": float(grp["log_rate"].median()),
            "log_time": float(grp["log_time"].median()),
            "log_area": float(grp["log_area"].median()),
            "process": list(grp["process"].mode())[0],
            "methodology": list(grp["Methodology"].mode())[0],
        })
    return pd.DataFrame(rows)

all_ref = ref_agg(df)

# ── Statistics for F4: area-rate relationship ─────────────────────────────
def rate_area_r(rows):
    """Pearson r of log_rate vs log_area at Reference level"""
    return float(rows["log_rate"].corr(rows["log_area"]))

def rate_area_r_within(rows, proc):
    sub = rows[rows["process"] == proc]
    if len(sub) < 3: return 0.0
    return float(sub["log_rate"].corr(sub["log_area"]))

def rate_area_partial(rows):
    """Partial Pearson r controlling for log_time"""
    from numpy.linalg import lstsq
    from scipy import stats as sp_stats
    sub = rows.dropna(subset=["log_rate", "log_area", "log_time"])
    if len(sub) < 10: return 0.0
    r_ya = sp_stats.pearsonr(sub["log_rate"], sub["log_area"])[0]
    r_yt = sp_stats.pearsonr(sub["log_rate"], sub["log_time"])[0]
    r_at = sp_stats.pearsonr(sub["log_area"], sub["log_time"])[0]
    denom = ((1 - r_yt**2) * (1 - r_at**2))**0.5
    if denom == 0: return 0.0
    return (r_ya - r_yt * r_at) / denom

F4_all_value = rate_area_r(all_ref)
F4_glacial = rate_area_r_within(all_ref, "glacial")
F4_fluvial = rate_area_r_within(all_ref, "fluvial")
F4_partial = rate_area_partial(all_ref)

print(f"=== F4: Area-rate relationship ===")
print(f"All refs: r={F4_all_value:.3f}")
print(f"Glacial: r={F4_glacial:.3f} (n={(all_ref['process']=='glacial').sum()})")
print(f"Fluvial: r={F4_fluvial:.3f} (n={(all_ref['process']=='fluvial').sum()})")
print(f"Partial r (controlling log_time): {F4_partial:.3f}")

# ── Statistics for F5: precipitation and slope controls ────────────────────
# Need covariate data from raw files
keep2 = ["Reference", "Erosion rate (mm/yr)", "Time interval (yr)", "Area (km2)",
         "Precipitation (mm/yr)", "Slope (m/km)", "process"]
df2 = pd.concat([glacial[[c for c in keep2 if c in glacial.columns]],
                 nonglacial[[c for c in keep2 if c in nonglacial.columns]]],
                ignore_index=True, join="inner")
df2 = df2[df2["Erosion rate (mm/yr)"] > 0]
df2 = df2[df2["Time interval (yr)"] > 0]
df2 = df2[df2["Area (km2)"] > 0]
df2["log_rate"] = np.log10(df2["Erosion rate (mm/yr)"])
df2["log_time"] = np.log10(df2["Time interval (yr)"])

mean_lr2 = df2["log_rate"].mean()
std_lr2 = df2["log_rate"].std()
df2["log_rate"] = df2["log_rate"].clip(mean_lr2 - 5 * std_lr2, mean_lr2 + 5 * std_lr2)

def ref_agg_cov(subset):
    rows = []
    for ref, grp in subset.groupby("Reference"):
        d = {"Reference": ref, "log_rate": float(grp["log_rate"].median()),
             "log_time": float(grp["log_time"].median()),
             "process": list(grp["process"].mode())[0]}
        for col in ["Precipitation (mm/yr)", "Slope (m/km)"]:
            vals = grp[col].dropna()
            d[col] = float(vals.median()) if len(vals) > 0 else np.nan
        rows.append(d)
    return pd.DataFrame(rows)

all_ref_cov = ref_agg_cov(df2)

def precip_r(rows):
    sub = rows.dropna(subset=["Precipitation (mm/yr)"])
    if len(sub) < 5: return 0.0
    return float(sub["log_rate"].corr(sub["Precipitation (mm/yr)"]))

def slope_r(rows):
    sub = rows.dropna(subset=["Slope (m/km)"])
    if len(sub) < 5: return 0.0
    return float(sub["log_rate"].corr(sub["Slope (m/km)"]))

def precip_r_within(rows, proc):
    sub = rows[rows["process"] == proc].dropna(subset=["Precipitation (mm/yr)"])
    if len(sub) < 5: return 0.0
    return float(sub["log_rate"].corr(sub["Precipitation (mm/yr)"]))

def slope_r_within(rows, proc):
    sub = rows[rows["process"] == proc].dropna(subset=["Slope (m/km)"])
    if len(sub) < 5: return 0.0
    return float(sub["log_rate"].corr(sub["Slope (m/km)"]))

print(f"\n=== F5: Precipitation and slope controls ===")
print(f"Precip vs log_rate all: r={precip_r(all_ref_cov):.3f}")
print(f"  Glacial: r={precip_r_within(all_ref_cov, 'glacial'):.3f}")
print(f"  Fluvial: r={precip_r_within(all_ref_cov, 'fluvial'):.3f}")
print(f"Slope vs log_rate all: r={slope_r(all_ref_cov):.3f}")
print(f"  Glacial: r={slope_r_within(all_ref_cov, 'glacial'):.3f}")
print(f"  Fluvial: r={slope_r_within(all_ref_cov, 'fluvial'):.3f}")

# ── Register F4: Area-rate relationship (exploratory) ─────────────────────
ev.exploratory("F4",
               "Erosion rate correlates positively with catchment area at the Reference level; "
               "larger catchments erode faster per unit area, and this relationship is not simply "
               "a timescale artifact",
               rate_area_r, all_ref, units="Reference",
               metric="Pearson r of log10(rate) vs log10(area)")

# Create area halves for boundary analysis
all_ref["area_half"] = pd.qcut(all_ref["log_area"], 2,
                               labels=["smaller area", "larger area"],
                               duplicates="drop").astype(str) if all_ref["log_area"].nunique() > 4 else "all"

nums4 = ev.final_numbers("F4", rate_area_r, all_ref, units="Reference", name="rate_area_r",
                         values={
                             "rate_area_r_glacial": F4_glacial,
                             "rate_area_r_fluvial": F4_fluvial,
                             "partial_r_controlling_log_time": F4_partial,
                             "n_references": len(all_ref),
                         })

ev.evidence_suite("F4", rate_area_r, all_ref, units="Reference",
                  variants={"spearman": lambda r: float(r["log_rate"].corr(r["log_area"], method="spearman")),
                            "glacial_only": lambda r: rate_area_r_within(r, "glacial"),
                            "fluvial_only": lambda r: rate_area_r_within(r, "fluvial")},
                  boundary_by="area_half", null=0.0,
                  holds=lambda r: abs(r) > 0.1)

ev.next_test_rule("F4", "Pearson r of log10(rate) vs log10(area) at Reference level",
                  "catchments spanning >3 orders of magnitude in area with controlled timescale",
                  "abs>", 0.1)

# ── Register F5: Precipitation and slope as rate predictors (exploratory) ──
ev.exploratory("F5",
               "Precipitation and slope are positive predictors of erosion rate across both glacial "
               "and fluvial settings; higher precipitation and steeper slopes correlate with higher rates",
               lambda r: precip_r(r) + slope_r(r), all_ref_cov, units="Reference",
               metric="sum of Pearson r(log_rate, precip) and Pearson r(log_rate, slope)")

nums5 = ev.final_numbers("F5", lambda r: precip_r(r) + slope_r(r), all_ref_cov,
                         units="Reference", name="precip_plus_slope_r",
                         values={
                             "precip_pearson_r_all": precip_r(all_ref_cov),
                             "slope_pearson_r_all": slope_r(all_ref_cov),
                             "precip_pearson_r_glacial": precip_r_within(all_ref_cov, "glacial"),
                             "precip_pearson_r_fluvial": precip_r_within(all_ref_cov, "fluvial"),
                             "slope_pearson_r_glacial": slope_r_within(all_ref_cov, "glacial"),
                             "slope_pearson_r_fluvial": slope_r_within(all_ref_cov, "fluvial"),
                             "n_references_with_precip": int(all_ref_cov["Precipitation (mm/yr)"].notna().sum()),
                             "n_references_with_slope": int(all_ref_cov["Slope (m/km)"].notna().sum()),
                         })

ev.evidence_suite("F5", lambda r: precip_r(r) + slope_r(r), all_ref_cov, units="Reference",
                  variants={"precip_only": lambda r: precip_r(r),
                            "slope_only": lambda r: slope_r(r)},
                  boundary_by="process", null=0.0,
                  holds=lambda r: r > 0.3)

ev.next_test_rule("F5", "Sum of Pearson r(log10(rate), precipitation) and Pearson r(log10(rate), slope)",
                  "sites with collocated precipitation and slope measurements, controlling for timescale and method",
                  ">", 0.3)

print("\nF4 and F5 exploratory findings registered successfully.")
print(f"F4 rate_area_r: {nums4['rate_area_r_all_units']}")
print(f"F5 precip+slope_r: {nums5['precip_plus_slope_r_all_units']}")

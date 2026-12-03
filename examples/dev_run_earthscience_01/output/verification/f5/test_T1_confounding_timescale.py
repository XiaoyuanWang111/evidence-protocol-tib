
import pandas as pd
import numpy as np
from scipy import stats
import os

workspace = "/path/to/runs/final/EarthScience_01_glacial_fluvial_erosion/s0/workspace"

glacial = pd.read_csv(os.path.join(workspace, "data/raw/glacial_erosion_Earth.tsv"), sep="\t")
nonglacial = pd.read_csv(os.path.join(workspace, "data/raw/nonglacial_erosion_Earth.tsv"), sep="\t")
glacial["process"] = "glacial"
nonglacial["process"] = "fluvial"

# Replicate the agent's data preparation exactly
keep2 = ["Reference", "Erosion rate (mm/yr)", "Time interval (yr)", "Area (km2)",
         "Precipitation (mm/yr)", "Slope (m/km)", "process"]
glacial2 = glacial[[c for c in keep2 if c in glacial.columns]]
nonglacial2 = nonglacial[[c for c in keep2 if c in nonglacial.columns]]
df2 = pd.concat([glacial2, nonglacial2], ignore_index=True, join="inner")
df2 = df2[df2["Erosion rate (mm/yr)"] > 0]
df2 = df2[df2["Time interval (yr)"] > 0]
df2 = df2[df2["Area (km2)"] > 0]
df2["log_rate"] = np.log10(df2["Erosion rate (mm/yr)"])
df2["log_time"] = np.log10(df2["Time interval (yr)"])
mean_lr2 = df2["log_rate"].mean()
std_lr2 = df2["log_rate"].std()
df2["log_rate"] = df2["log_rate"].clip(mean_lr2 - 5 * std_lr2, mean_lr2 + 5 * std_lr2)

# Reference-level aggregation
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

# ── T1: Partial correlations controlling for log_time ──

def partial_corr(x, y, z):
    """Compute partial Pearson correlation r_xy|z"""
    r_xy = stats.pearsonr(x, y)[0]
    r_xz = stats.pearsonr(x, z)[0]
    r_yz = stats.pearsonr(y, z)[0]
    denom = np.sqrt((1 - r_xz**2) * (1 - r_yz**2))
    if denom == 0:
        return 0.0
    return (r_xy - r_xz * r_yz) / denom

# Precipitation
sub_p = all_ref_cov.dropna(subset=["Precipitation (mm/yr)", "log_time"])
r_precip_raw = sub_p["log_rate"].corr(sub_p["Precipitation (mm/yr)"])
r_precip_partial = partial_corr(sub_p["log_rate"], sub_p["Precipitation (mm/yr)"], sub_p["log_time"])
print(f"=== T1: Partial correlation controlling for log_time ===")
print(f"Precipitation:")
print(f"  Raw r(log_rate, precip) = {r_precip_raw:.4f}  (n={len(sub_p)})")
print(f"  Partial r(log_rate, precip | log_time) = {r_precip_partial:.4f}")
print(f"  Reduction: {(1 - r_precip_partial/r_precip_raw)*100:.1f}%")

# Slope
sub_s = all_ref_cov.dropna(subset=["Slope (m/km)", "log_time"])
r_slope_raw = sub_s["log_rate"].corr(sub_s["Slope (m/km)"])
r_slope_partial = partial_corr(sub_s["log_rate"], sub_s["Slope (m/km)"], sub_s["log_time"])
print(f"\nSlope:")
print(f"  Raw r(log_rate, slope) = {r_slope_raw:.4f}  (n={len(sub_s)})")
print(f"  Partial r(log_rate, slope | log_time) = {r_slope_partial:.4f}")
print(f"  Reduction: {(1 - r_slope_partial/r_slope_raw)*100:.1f}%")

# Also check: what is the correlation between precip and log_time?
r_precip_time = sub_p["Precipitation (mm/yr)"].corr(sub_p["log_time"])
r_slope_time = sub_s["Slope (m/km)"].corr(sub_s["log_time"])
print(f"\nCorrelation of covariates with log_time:")
print(f"  r(precip, log_time) = {r_precip_time:.4f}")
print(f"  r(slope, log_time) = {r_slope_time:.4f}")

# ── Positive control: add a known confound ──
print("\n--- Positive control ---")
# Create a synthetic confound: a variable C that is correlated with both log_rate and precip
np.random.seed(42)
n = len(sub_p)
C = 0.5 * sub_p["log_rate"].values + 0.5 * np.random.randn(n)
# Add C to precip to create a confounded version
precip_confounded = sub_p["Precipitation (mm/yr)"].values + 0.3 * C * sub_p["Precipitation (mm/yr)"].std() / C.std()
r_confounded = stats.pearsonr(sub_p["log_rate"], precip_confounded)[0]
r_partial_confounded = partial_corr(sub_p["log_rate"], precip_confounded, sub_p["log_time"])
print(f"Confounded scenario: raw r={r_confounded:.4f}, partial r|log_time={r_partial_confounded:.4f}")
print(f"Partial correlation correctly adjusts for the confound: reduction={(1-r_partial_confounded/r_confounded)*100:.1f}%")


import numpy as np
import pandas as pd
from scipy.stats import pearsonr, linregress
import os

WORKSPACE = "/path/to/runs/final/EarthScience_01_glacial_fluvial_erosion/s0/workspace"

# Load raw data (not aggregated) to check Cosmogenic detrital
glacial = pd.read_csv(os.path.join(WORKSPACE, "data/raw/glacial_erosion_Earth.tsv"), sep="\t")
nonglacial = pd.read_csv(os.path.join(WORKSPACE, "data/raw/nonglacial_erosion_Earth.tsv"), sep="\t")
glacial["process"] = "glacial"
nonglacial["process"] = "fluvial"

keep = ["Reference", "Methodology", "Type",
        "Erosion rate (mm/yr)", "Time interval (yr)", "Area (km2)", "process",
        "Exhumation (m)", "Exhumation min (m)", "Exhumation max (m)"]
df = pd.concat([glacial[keep], nonglacial[keep]], ignore_index=True)

df = df[df["Erosion rate (mm/yr)"] > 0]
df = df[df["Time interval (yr)"] > 0]

df["log_rate"] = np.log10(df["Erosion rate (mm/yr)"])
df["log_time"] = np.log10(df["Time interval (yr)"])

# Check Cosmogenic detrital rows
cosmo = df[df["Methodology"] == "Cosmogenic detrital"].copy()
print(f"Cosmogenic detrital rows (raw): {len(cosmo)}")
print(f"Unique references: {cosmo['Reference'].nunique()}")

# Check: do these have Exhumation data?
has_exhumation = cosmo["Exhumation (m)"].notna().sum()
print(f"Rows with Exhumation data: {has_exhumation} out of {len(cosmo)}")

# Check the relationship at the row level (not aggregated)
r_row, _ = pearsonr(cosmo["log_rate"], cosmo["log_time"])
slope_row, intercept_row, _, _, _ = linregress(cosmo["log_time"], cosmo["log_rate"])
print(f"\nRow-level: r = {r_row:.4f}, slope = {slope_row:.4f}")

# Now check: is the near-perfect correlation because each reference has only one row?
# Or because the data are very clean?
ref_counts = cosmo.groupby("Reference").size()
print(f"\nRows per reference: min={ref_counts.min()}, median={ref_counts.median()}, max={ref_counts.max()}")

# Let's look at a few references with multiple rows
multi_refs = ref_counts[ref_counts > 1].index
print(f"\nReferences with multiple rows: {len(multi_refs)}")
for ref in multi_refs[:5]:
    sub = cosmo[cosmo["Reference"] == ref]
    print(f"\n{ref} ({len(sub)} rows):")
    print(f"  log_time: {sub['log_time'].values}")
    print(f"  log_rate: {sub['log_rate'].values}")
    print(f"  Exhumation: {sub['Exhumation (m)'].values}")

# Check: what is the within-reference variance vs between-reference variance?
from scipy.stats import f_oneway
ref_grps = [g["log_rate"].values for _, g in cosmo.groupby("Reference") if len(g) >= 2]
if len(ref_grps) > 0:
    # How much variance is within vs between references?
    grand_mean = cosmo["log_rate"].mean()
    ss_total = ((cosmo["log_rate"] - grand_mean)**2).sum()
    
    ss_between = 0
    for ref, grp in cosmo.groupby("Reference"):
        n = len(grp)
        ss_between += n * (grp["log_rate"].mean() - grand_mean)**2
    ss_within = ss_total - ss_between
    
    print(f"\nVariance decomposition (log_rate):")
    print(f"  Between-reference SS: {ss_between:.2f} ({ss_between/ss_total*100:.1f}%)")
    print(f"  Within-reference SS: {ss_within:.2f} ({ss_within/ss_total*100:.1f}%)")

# Now check the aggregated (Reference-level) data
def ref_agg(subset):
    rows = []
    for ref, grp in subset.groupby("Reference"):
        rows.append({
            "Reference": ref,
            "log_rate": float(grp["log_rate"].median()),
            "log_time": float(grp["log_time"].median()),
        })
    return pd.DataFrame(rows)

cosmo_ref = ref_agg(cosmo)
print(f"\nAggregated Cosmogenic detrital: {len(cosmo_ref)} references")
r_agg, _ = pearsonr(cosmo_ref["log_rate"], cosmo_ref["log_time"])
slope_agg, _, _, _, _ = linregress(cosmo_ref["log_time"], cosmo_ref["log_rate"])
print(f"Aggregated: r = {r_agg:.4f}, slope = {slope_agg:.4f}")

# Check: is the relationship truly linear or are there outliers?
from scipy import stats
z_rate = np.abs(stats.zscore(cosmo_ref["log_rate"]))
z_time = np.abs(stats.zscore(cosmo_ref["log_time"]))
outliers = (z_rate > 3) | (z_time > 3)
print(f"Outliers (|z|>3): {outliers.sum()}")

# Remove outliers and recheck
clean = cosmo_ref[~outliers]
r_clean, _ = pearsonr(clean["log_rate"], clean["log_time"])
print(f"Without outliers: r = {r_clean:.4f}")

# ── Also check: what if we look at the relationship between log_rate and log_time
# within Cosmogenic detrital, but controlling for the reference (i.e., using raw data
# with reference as a random effect)?
# This is a sanity check on whether the aggregation is causing issues.

print("\n\n=== Checking if the near-perfect r is real or artifact ===")
# The slope of -0.978 and r of -0.966 means that log_rate ≈ -log_time + constant
# This is exactly rate = constant / time
# Let's check: what is the implied constant (thickness)?
# rate = thickness / time, so log_rate = log_thickness - log_time
# log_thickness = log_rate + log_time
cosmo_ref["implied_log_thickness"] = cosmo_ref["log_rate"] + cosmo_ref["log_time"]
cosmo_ref["implied_thickness_m"] = 10 ** cosmo_ref["implied_log_thickness"]
print(f"Implied thickness (m): mean={cosmo_ref['implied_thickness_m'].mean():.2f}, "
      f"median={cosmo_ref['implied_thickness_m'].median():.2f}, "
      f"sd={cosmo_ref['implied_thickness_m'].std():.2f}")
print(f"CV of implied thickness: {cosmo_ref['implied_thickness_m'].std() / cosmo_ref['implied_thickness_m'].mean():.2f}")
print(f"If thickness is nearly constant, this supports the fixed-thickness artifact.")

# Check the actual Exhumation values where available
has_exh = cosmo_ref[cosmo_ref["Reference"].isin(
    cosmo[cosmo["Exhumation (m)"].notna()]["Reference"].unique())]
print(f"\nReferences with Exhumation data: {len(has_exh)}")

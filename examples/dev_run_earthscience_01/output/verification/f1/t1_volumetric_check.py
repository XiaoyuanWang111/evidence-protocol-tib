
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, linregress
import os

WORKSPACE = "/path/to/runs/final/EarthScience_01_glacial_fluvial_erosion/s0/workspace"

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

# Check Volumetric method
vol = df[df["Methodology"] == "Volumetric"].copy()
print(f"Volumetric rows: {len(vol)}")
print(f"Unique references: {vol['Reference'].nunique()}")

# Check: do Volumetric measurements have independent rate and time?
# Volumetric rate = sediment flux / area, time is measured independently
vol["computed_exhumation_m"] = vol["Erosion rate (mm/yr)"] * vol["Time interval (yr)"] / 1000
print(f"\nComputed exhumation (rate * time):")
print(f"  Mean: {vol['computed_exhumation_m'].mean():.2f} m")
print(f"  Median: {vol['computed_exhumation_m'].median():.2f} m")
print(f"  SD: {vol['computed_exhumation_m'].std():.2f} m")
print(f"  CV: {vol['computed_exhumation_m'].std() / vol['computed_exhumation_m'].mean():.2f}")
print(f"  Range: {vol['computed_exhumation_m'].min():.2f} to {vol['computed_exhumation_m'].max():.2f} m")

# The CV is much larger for Volumetric, meaning rate and time are more independent
log_rate_v = np.log10(vol["Erosion rate (mm/yr)"])
log_time_v = np.log10(vol["Time interval (yr)"])
log_exh_v = np.log10(vol["computed_exhumation_m"] * 1000)  # in mm

print(f"\nVariance decomposition (Volumetric):")
print(f"  var(log_rate) = {np.var(log_rate_v):.4f}")
print(f"  var(log_time) = {np.var(log_time_v):.4f}")
print(f"  var(log_exhumation) = {np.var(log_exh_v):.4f}")
print(f"  Ratio var(log_exh)/var(log_time) = {np.var(log_exh_v)/np.var(log_time_v):.4f}")

# Row-level correlation
r_vol_row, _ = pearsonr(log_rate_v, log_time_v)
print(f"\nRow-level Volumetric r = {r_vol_row:.4f}")

# Aggregate to reference level
def ref_agg(subset):
    rows = []
    for ref, grp in subset.groupby("Reference"):
        rows.append({
            "Reference": ref,
            "log_rate": float(grp["log_rate"].median()),
            "log_time": float(grp["log_time"].median()),
        })
    return pd.DataFrame(rows)

vol_ref = ref_agg(vol)
r_vol_ref, _ = pearsonr(vol_ref["log_rate"], vol_ref["log_time"])
print(f"Reference-level Volumetric r = {r_vol_ref:.4f}")

# Check Thermochronometric
thermo = df[df["Methodology"] == "Thermochronometric"].copy()
print(f"\n\n=== Thermochronometric ===")
print(f"Rows: {len(thermo)}, References: {thermo['Reference'].nunique()}")
thermo["computed_exhumation_m"] = thermo["Erosion rate (mm/yr)"] * thermo["Time interval (yr)"] / 1000
print(f"Computed exhumation: mean={thermo['computed_exhumation_m'].mean():.2f}, "
      f"CV={thermo['computed_exhumation_m'].std()/thermo['computed_exhumation_m'].mean():.2f}")

log_rate_th = np.log10(thermo["Erosion rate (mm/yr)"])
log_time_th = np.log10(thermo["Time interval (yr)"])
log_exh_th = np.log10(thermo["computed_exhumation_m"] * 1000)
print(f"var(log_exh)/var(log_time) = {np.var(log_exh_th)/np.var(log_time_th):.4f}")

# For thermochronometric data, the time is typically the cooling age,
# and rate = exhumation / time. If exhumation is independently measured (e.g., from
# thermobarometry), then rate and time are not mathematically coupled.
# But if exhumation is estimated from the same thermochronometer, there could be coupling.

# Let's check the Exhumation column for thermochronometric data
has_exh_thermo = thermo["Exhumation (m)"].notna().sum()
print(f"Rows with Exhumation data: {has_exh_thermo} out of {len(thermo)}")

# ── Now let's compute the overall correlation excluding Cosmogenic methods ──
print("\n\n=== Overall correlation excluding Cosmogenic methods ===")
non_cosmo = df[~df["Methodology"].str.contains("Cosmogenic", na=False)].copy()
non_cosmo = non_cosmo[non_cosmo["Methodology"] != "Relief"]

# Winsorize
mean_lr = non_cosmo["log_rate"].mean()
std_lr = non_cosmo["log_rate"].std()
non_cosmo["log_rate"] = non_cosmo["log_rate"].clip(mean_lr - 5 * std_lr, mean_lr + 5 * std_lr)

non_cosmo_ref = ref_agg(non_cosmo)
r_nc, p_nc = pearsonr(non_cosmo_ref["log_rate"], non_cosmo_ref["log_time"])
print(f"Excluding Cosmogenic: r = {r_nc:.4f}, p = {p_nc:.6f}, n = {len(non_cosmo_ref)}")

# Excluding Cosmogenic AND Thermochronometric
non_cosmo_thermo = df[~df["Methodology"].str.contains("Cosmogenic|Thermochronometric", na=False)].copy()
non_cosmo_thermo = non_cosmo_thermo[non_cosmo_thermo["Methodology"] != "Relief"]
mean_lr2 = non_cosmo_thermo["log_rate"].mean()
std_lr2 = non_cosmo_thermo["log_rate"].std()
non_cosmo_thermo["log_rate"] = non_cosmo_thermo["log_rate"].clip(mean_lr2 - 5 * std_lr2, mean_lr2 + 5 * std_lr2)
nc_t_ref = ref_agg(non_cosmo_thermo)
r_nct, p_nct = pearsonr(nc_t_ref["log_rate"], nc_t_ref["log_time"])
print(f"Excluding Cosmogenic & Thermochronometric: r = {r_nct:.4f}, p = {p_nct:.6f}, n = {len(nc_t_ref)}")

# Only Volumetric
vol_only = ref_agg(vol)
r_vol_only, p_vol_only = pearsonr(vol_only["log_rate"], vol_only["log_time"])
print(f"Only Volumetric: r = {r_vol_only:.4f}, p = {p_vol_only:.6f}, n = {len(vol_only)}")

# ── Check: what about the agent's permutation test? ──
# The permutation test shuffles log_time across units. This preserves the
# between-method structure (since methods have different time ranges).
# But the test is testing whether the overall correlation is different from zero,
# which it is - but the correlation is driven by between-method differences,
# not a within-method timescale effect.

print("\n\n=== Summary ===")
print("The overall r = -0.236 is driven by:")
print("1. Cosmogenic methods (54% of refs): r ≈ -0.97 due to MATHEMATICAL COUPLING")
print("   (rate × time = attenuation length, a constant)")
print("2. Volumetric method (41% of refs): r = +0.27 (OPPOSITE of Sadler effect)")
print("3. Thermochronometric (5% of refs): r = -0.78 (small sample)")
print(f"\nWhen Cosmogenic methods are excluded: r = {r_nc:.4f} (p = {p_nc:.6f})")
print(f"When only Volumetric (independent measurements): r = {r_vol_only:.4f}")

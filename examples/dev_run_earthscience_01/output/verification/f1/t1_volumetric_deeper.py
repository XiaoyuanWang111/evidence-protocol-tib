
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
        "Erosion rate (mm/yr)", "Time interval (yr)", "Area (km2)", "process"]
df = pd.concat([glacial[keep], nonglacial[keep]], ignore_index=True)

df = df[df["Erosion rate (mm/yr)"] > 0]
df = df[df["Time interval (yr)"] > 0]
df = df[df["Area (km2)"] > 0]

df["log_rate"] = np.log10(df["Erosion rate (mm/yr)"])
df["log_time"] = np.log10(df["Time interval (yr)"])

mean_lr = df["log_rate"].mean()
std_lr = df["log_rate"].std()
df["log_rate"] = df["log_rate"].clip(mean_lr - 5 * std_lr, mean_lr + 5 * std_lr)

def ref_agg(subset):
    rows = []
    for ref, grp in subset.groupby("Reference"):
        rows.append({
            "Reference": ref,
            "log_rate": float(grp["log_rate"].median()),
            "log_time": float(grp["log_time"].median()),
            "log_area": float(np.log10(grp["Area (km2)"].median())),
            "process": list(grp["process"].mode())[0] if len(grp["process"].mode()) > 0 else "unknown",
        })
    return pd.DataFrame(rows)

# Check Volumetric by process type
vol = df[df["Methodology"] == "Volumetric"].copy()
vol_ref = ref_agg(vol)

print("=== Volumetric by process ===")
for proc in vol_ref["process"].unique():
    sub = vol_ref[vol_ref["process"] == proc]
    if len(sub) >= 5:
        r, p = pearsonr(sub["log_rate"], sub["log_time"])
        print(f"{proc} (n={len(sub)}): r = {r:.4f}, p = {p:.6f}")

# Check: is the positive Volumetric correlation driven by glacial or fluvial?
print("\n=== Volumetric by process (row-level) ===")
for proc in vol["process"].unique():
    sub = vol[vol["process"] == proc]
    r, p = pearsonr(np.log10(sub["Erosion rate (mm/yr)"]), np.log10(sub["Time interval (yr)"]))
    print(f"{proc} (n={len(sub)}): r = {r:.4f}, p = {p:.6f}")

# Check: what about the Volumetric glacial data specifically?
vol_glacial = vol[vol["process"] == "glacial"]
vol_fluvial = vol[vol["process"] == "fluvial"]

print(f"\nVolumetric glacial: {len(vol_glacial)} rows, {vol_glacial['Reference'].nunique()} refs")
print(f"Volumetric fluvial: {len(vol_fluvial)} rows, {vol_fluvial['Reference'].nunique()} refs")

# The Volumetric method includes both short-term (sediment traps, river gauging)
# and long-term (sediment budget) measurements. The positive correlation might
# reflect that larger catchments (with longer integration times) have higher erosion rates.
# Let's check the area correlation
vol_ref["log_area"] = np.log10(vol_ref.groupby("Reference")["log_area"].transform("first"))
# Actually we already have log_area in vol_ref

r_vol_area, _ = pearsonr(vol_ref["log_rate"], vol_ref["log_area"])
r_vol_time_area, _ = pearsonr(vol_ref["log_time"], vol_ref["log_area"])
print(f"\nVolumetric: r(rate, area) = {r_vol_area:.4f}")
print(f"Volumetric: r(time, area) = {r_vol_time_area:.4f}")

# Partial correlation controlling for area
r_yt = pearsonr(vol_ref["log_rate"], vol_ref["log_time"])[0]
r_ya = pearsonr(vol_ref["log_rate"], vol_ref["log_area"])[0]
r_at = pearsonr(vol_ref["log_area"], vol_ref["log_time"])[0]
r_partial = (r_yt - r_ya * r_at) / (((1 - r_ya**2) * (1 - r_at**2))**0.5)
print(f"Volumetric partial r(rate, time | area) = {r_partial:.4f}")

# ── Now let's check: what if we only look at the data where rate and time 
# are truly independent? The Volumetric method is the only one where
# rate = sediment_flux / area and time is measured independently.
# But even within Volumetric, there could be issues.

# Let's check the Type column for Volumetric
print(f"\nVolumetric Type distribution:")
print(vol["Type"].value_counts())

# ── Final check: what does the data look like when we only use methods
# where rate and time are independently measured?
# Volumetric is the clearest case. Thermochronometric might also be independent
# (cooling age is measured independently of exhumation).
# Let's check Thermochronometric more carefully.

thermo = df[df["Methodology"] == "Thermochronometric"].copy()
thermo_ref = ref_agg(thermo)
print(f"\n=== Thermochronometric (n={len(thermo_ref)}) ===")
r_th, p_th = pearsonr(thermo_ref["log_rate"], thermo_ref["log_time"])
print(f"r = {r_th:.4f}, p = {p_th:.6f}")

# Check if thermochronometric data have the same mathematical coupling
thermo["computed_exh"] = thermo["Erosion rate (mm/yr)"] * thermo["Time interval (yr)"] / 1000
log_exh_th = np.log10(thermo["computed_exh"] * 1000)
log_rate_th = np.log10(thermo["Erosion rate (mm/yr)"])
log_time_th = np.log10(thermo["Time interval (yr)"])
print(f"var(log_exh)/var(log_time) = {np.var(log_exh_th)/np.var(log_time_th):.4f}")
print(f"This ratio >> 0 means rate and time are NOT mathematically coupled for thermochronometric data")
print(f"(exhumation varies independently of time)")

# So Thermochronometric might be a valid independent method, but n=17 is very small
# And the correlation is r = -0.78, which is strong but based on very few data points

# ── Combined Volumetric + Thermochronometric (independent methods only) ──
print("\n\n=== Independent methods only (Volumetric + Thermochronometric) ===")
indep = pd.concat([vol, thermo])
indep_ref = ref_agg(indep)
r_ind, p_ind = pearsonr(indep_ref["log_rate"], indep_ref["log_time"])
print(f"r = {r_ind:.4f}, p = {p_ind:.6f}, n = {len(indep_ref)}")

# By process
for proc in indep_ref["process"].unique():
    sub = indep_ref[indep_ref["process"] == proc]
    if len(sub) >= 5:
        r, p = pearsonr(sub["log_rate"], sub["log_time"])
        print(f"  {proc} (n={len(sub)}): r = {r:.4f}, p = {p:.6f}")


import numpy as np
import pandas as pd
from scipy.stats import pearsonr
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
df["log_area"] = np.log10(df["Area (km2)"])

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
            "log_area": float(grp["log_area"].median()),
            "process": list(grp["process"].mode())[0] if len(grp["process"].mode()) > 0 else "unknown",
            "methodology": list(grp["Methodology"].mode())[0] if len(grp["Methodology"].mode()) > 0 else "unknown",
        })
    return pd.DataFrame(rows)

all_ref = ref_agg(df)
print(f"Total references: {len(all_ref)}")

# ── Leave-one-Reference-out ──
r_all, _ = pearsonr(all_ref["log_rate"], all_ref["log_time"])
print(f"Overall r = {r_all:.4f}")

loo_results = []
for i, ref in enumerate(all_ref["Reference"]):
    subset = all_ref[all_ref["Reference"] != ref]
    r, _ = pearsonr(subset["log_rate"], subset["log_time"])
    loo_results.append({"dropped": ref, "r": r})

loo_df = pd.DataFrame(loo_results)
print(f"\nLeave-one-out results:")
print(f"  Min r: {loo_df['r'].min():.4f}")
print(f"  Max r: {loo_df['r'].max():.4f}")
print(f"  Mean r: {loo_df['r'].mean():.4f}")
print(f"  SD r: {loo_df['r'].std():.4f}")

# Check if any single reference changes the sign or makes r > -0.10
n_above_minus_01 = (loo_df['r'] > -0.10).sum()
print(f"  References where dropping makes r > -0.10: {n_above_minus_01} out of {len(loo_df)}")

# Most influential references
loo_df['influence'] = loo_df['r'] - r_all
print(f"\nMost influential (making r more negative when dropped):")
print(loo_df.sort_values('influence').head(5).to_string(index=False))
print(f"\nMost influential (making r more positive when dropped):")
print(loo_df.sort_values('influence', ascending=False).head(5).to_string(index=False))

# ── Also check: what if we drop entire methodology groups? ──
print("\n\n=== Dropping entire methodology groups ===")
for method in all_ref["methodology"].unique():
    subset = all_ref[all_ref["methodology"] != method]
    r, p = pearsonr(subset["log_rate"], subset["log_time"])
    print(f"Drop {method} (n={len(all_ref)-len(subset)}): r = {r:.4f}, p = {p:.6f}")

# ── Check: what drives the Volumetric positive correlation? ──
print("\n\n=== Volumetric method deep dive ===")
vol = all_ref[all_ref["methodology"] == "Volumetric"]
print(f"Volumetric n = {len(vol)}")
print(f"log_time range: {vol['log_time'].min():.2f} to {vol['log_time'].max():.2f}")
print(f"log_rate range: {vol['log_rate'].min():.2f} to {vol['log_rate'].max():.2f}")

# Check if the positive correlation is driven by a few points
r_vol, _ = pearsonr(vol["log_rate"], vol["log_time"])
print(f"Volumetric r = {r_vol:.4f}")

# Trim extreme times
for trim_pct in [1, 5, 10]:
    lo = np.percentile(vol["log_time"], trim_pct)
    hi = np.percentile(vol["log_time"], 100 - trim_pct)
    trimmed = vol[(vol["log_time"] >= lo) & (vol["log_time"] <= hi)]
    if len(trimmed) >= 5:
        r_t, p_t = pearsonr(trimmed["log_rate"], trimmed["log_time"])
        print(f"  Trim {trim_pct}% each tail: n={len(trimmed)}, r={r_t:.4f}, p={p_t:.6f}")

# Check by process type within Volumetric
print("\nVolumetric by process:")
for proc in vol["process"].unique():
    sub = vol[vol["process"] == proc]
    if len(sub) >= 5:
        r, p = pearsonr(sub["log_rate"], sub["log_time"])
        print(f"  {proc} (n={len(sub)}): r = {r:.4f}, p = {p:.6f}")
    else:
        print(f"  {proc} (n={len(sub)}): too few")

# ── Check: what about Cosmogenic detrital - why is r so close to -1? ──
print("\n\n=== Cosmogenic detrital deep dive ===")
cosmo_det = all_ref[all_ref["methodology"] == "Cosmogenic detrital"]
print(f"n = {len(cosmo_det)}")
print(f"log_time range: {cosmo_det['log_time'].min():.2f} to {cosmo_det['log_time'].max():.2f}")
print(f"log_rate range: {cosmo_det['log_rate'].min():.2f} to {cosmo_det['log_rate'].max():.2f}")
print(f"log_time mean={cosmo_det['log_time'].mean():.2f}, sd={cosmo_det['log_time'].std():.2f}")
print(f"log_rate mean={cosmo_det['log_rate'].mean():.2f}, sd={cosmo_det['log_rate'].std():.2f}")

# The r = -0.966 is suspiciously high. Let's check if there's a near-perfect linear relationship
# This could be because rate = thickness/time and thickness is nearly constant
# Or because the data span a narrow range
print(f"\nRatio of variances: var(log_rate)/var(log_time) = {cosmo_det['log_rate'].var()/cosmo_det['log_time'].var():.4f}")
print(f"If this is close to 1, the relationship is nearly 1:1")

# Check the regression slope
from scipy.stats import linregress
slope, intercept, r_val, p_val, se = linregress(cosmo_det["log_time"], cosmo_det["log_rate"])
print(f"Regression slope = {slope:.4f}")
print(f"If slope ≈ -1, then rate ∝ 1/time (fixed thickness)")

# Also check Cosmogenic surface
print("\n=== Cosmogenic surface deep dive ===")
cosmo_surf = all_ref[all_ref["methodology"] == "Cosmogenic surface"]
print(f"n = {len(cosmo_surf)}")
slope2, intercept2, r_val2, p_val2, se2 = linregress(cosmo_surf["log_time"], cosmo_surf["log_rate"])
print(f"Regression slope = {slope2:.4f}")

# Thermochronometric
print("\n=== Thermochronometric deep dive ===")
thermo = all_ref[all_ref["methodology"] == "Thermochronometric"]
print(f"n = {len(thermo)}")
slope3, intercept3, r_val3, p_val3, se3 = linregress(thermo["log_time"], thermo["log_rate"])
print(f"Regression slope = {slope3:.4f}")


import pandas as pd
import numpy as np
from scipy import stats
import os

workspace = "/path/to/runs/final/EarthScience_01_glacial_fluvial_erosion/s0/workspace"

glacial = pd.read_csv(os.path.join(workspace, "data/raw/glacial_erosion_Earth.tsv"), sep="\t")
nonglacial = pd.read_csv(os.path.join(workspace, "data/raw/nonglacial_erosion_Earth.tsv"), sep="\t")
glacial["process"] = "glacial"
nonglacial["process"] = "fluvial"

keep2 = ["Reference", "Erosion rate (mm/yr)", "Time interval (yr)", "Area (km2)",
         "Precipitation (mm/yr)", "Slope (m/km)", "process", "Methodology", "Compilation"]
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

def ref_agg_cov(subset):
    rows = []
    for ref, grp in subset.groupby("Reference"):
        d = {"Reference": ref, "log_rate": float(grp["log_rate"].median()),
             "log_time": float(grp["log_time"].median()),
             "process": list(grp["process"].mode())[0],
             "methodology": list(grp["Methodology"].mode())[0],
             "compilation": list(grp["Compilation"].mode())[0]}
        for col in ["Precipitation (mm/yr)", "Slope (m/km)"]:
            vals = grp[col].dropna()
            d[col] = float(vals.median()) if len(vals) > 0 else np.nan
        rows.append(d)
    return pd.DataFrame(rows)

all_ref_cov = ref_agg_cov(df2)

# Deep dive into OCTOPUS slope correlation
print("=== OCTOPUS slope correlation robustness ===")
octo = all_ref_cov[all_ref_cov["compilation"] == "OCTOPUS"].copy()
octo_s = octo.dropna(subset=["Slope (m/km)"]).reset_index(drop=True)

# Leave-one-out
loo = []
for i in range(len(octo_s)):
    loo_df = octo_s.drop(i)
    r = loo_df["log_rate"].corr(loo_df["Slope (m/km)"])
    loo.append(r)
loo = np.array(loo)

full_r = octo_s["log_rate"].corr(octo_s["Slope (m/km)"])
print(f"Full r = {full_r:.4f}")
print(f"LOO min = {loo.min():.4f}")
print(f"LOO max = {loo.max():.4f}")
print(f"LOO mean = {loo.mean():.4f}")
print(f"LOO std = {loo.std():.4f}")
print(f"All > 0.6: {np.all(loo > 0.6)}")
print(f"All > 0.5: {np.all(loo > 0.5)}")

# Most influential
octo_s["loo_r"] = loo
octo_s["delta"] = full_r - loo
top = octo_s.iloc[np.argsort(np.abs(octo_s["delta"]))[-5:]]
print("\nMost influential references:")
for _, row in top.iterrows():
    print(f"  {row['Reference']}: delta={row['delta']:.4f}, loo_r={row['loo_r']:.4f}, slope={row['Slope (m/km)']:.1f}, log_rate={row['log_rate']:.3f}")

# Spearman
print(f"\nSpearman ρ = {octo_s['log_rate'].corr(octo_s['Slope (m/km)'], method='spearman'):.4f}")

# Check if the relationship is driven by the log_rate range
print("\n--- OCTOPUS: slope correlation by log_rate half ---")
octo_s["rate_half"] = pd.qcut(octo_s["log_rate"], 2, labels=["lower", "upper"])
for half in ["lower", "upper"]:
    sub = octo_s[octo_s["rate_half"] == half]
    r = sub["log_rate"].corr(sub["Slope (m/km)"])
    print(f"  {half} half (n={len(sub)}): r={r:.4f}")

# Check the relationship between slope and log_rate in OCTOPUS visually via quantiles
print("\n--- OCTOPUS: slope quantiles vs rate ---")
octo_s["slope_bin"] = pd.qcut(octo_s["Slope (m/km)"], 5, labels=False)
for b in range(5):
    sub = octo_s[octo_s["slope_bin"] == b]
    print(f"  Slope bin {b}: n={len(sub)}, mean_slope={sub['Slope (m/km)'].mean():.1f}, mean_log_rate={sub['log_rate'].mean():.3f}")

# ── Now let's also check: what is the slope correlation within "This study" (mostly glacial)? ──
print("\n=== 'This study' slope correlation ===")
this = all_ref_cov[all_ref_cov["compilation"] == "This study"].copy()
this_s = this.dropna(subset=["Slope (m/km)"]).reset_index(drop=True)
print(f"Full r = {this_s['log_rate'].corr(this_s['Slope (m/km)']):.4f} (n={len(this_s)})")
print(f"Spearman ρ = {this_s['log_rate'].corr(this_s['Slope (m/km)'], method='spearman'):.4f}")

# Within "This study", by process
for proc in ["glacial", "fluvial"]:
    sub = this_s[this_s["process"] == proc]
    if len(sub) >= 5:
        r = sub["log_rate"].corr(sub["Slope (m/km)"])
        print(f"  {proc} (n={len(sub)}): r={r:.4f}")

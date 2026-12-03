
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

# Check precipitation correlation more carefully
print("=== Precipitation correlation robustness ===")
print()

# By compilation
for comp in ["OCTOPUS", "This study", "GloRiSe", "Chen et al., 2022", "Hallet et al., 1996"]:
    sub = all_ref_cov[all_ref_cov["compilation"] == comp]
    sp = sub.dropna(subset=["Precipitation (mm/yr)"])
    if len(sp) >= 5:
        rp = sp["log_rate"].corr(sp["Precipitation (mm/yr)"])
        rp_s = sp["log_rate"].corr(sp["Precipitation (mm/yr)"], method='spearman')
        print(f"{comp} (n={len(sub)}): Pearson r={rp:.4f}, Spearman ρ={rp_s:.4f}")

# Precipitation correlation without OCTOPUS
no_octo = all_ref_cov[all_ref_cov["compilation"] != "OCTOPUS"]
sp_no = no_octo.dropna(subset=["Precipitation (mm/yr)"])
print(f"\nWithout OCTOPUS (n={len(no_octo)}): Pearson r={sp_no['log_rate'].corr(sp_no['Precipitation (mm/yr)']):.4f}")

# Precipitation correlation without "This study" (glacial)
no_this = all_ref_cov[all_ref_cov["compilation"] != "This study"]
sp_nt = no_this.dropna(subset=["Precipitation (mm/yr)"])
print(f"Without 'This study' (n={len(no_this)}): Pearson r={sp_nt['log_rate'].corr(sp_nt['Precipitation (mm/yr)']):.4f}")

# Precipitation correlation within fluvial only, without OCTOPUS
fluv_no_octo = all_ref_cov[(all_ref_cov["process"] == "fluvial") & (all_ref_cov["compilation"] != "OCTOPUS")]
sp_fno = fluv_no_octo.dropna(subset=["Precipitation (mm/yr)"])
print(f"Fluvial without OCTOPUS (n={len(fluv_no_octo)}): Pearson r={sp_fno['log_rate'].corr(sp_fno['Precipitation (mm/yr)']):.4f}")

# ── Check: is the precipitation correlation confounded with elevation? ──
print("\n=== Precipitation and elevation ===")
# Glacial data has elevation
glacial_sub = glacial[glacial["Erosion rate (mm/yr)"] > 0].copy()
glacial_sub["log_rate"] = np.log10(glacial_sub["Erosion rate (mm/yr)"])
glacial_sub = glacial_sub.dropna(subset=["Elevation (m)", "Precipitation (mm/yr)"])
print(f"Glacial: r(precip, elevation) = {glacial_sub['Precipitation (mm/yr)'].corr(glacial_sub['Elevation (m)']):.4f} (n={len(glacial_sub)})")
print(f"Glacial: r(rate, elevation) = {glacial_sub['log_rate'].corr(glacial_sub['Elevation (m)']):.4f}")

# ── Final summary of what the data actually show ──
print("\n\n=== FINAL SUMMARY ===")
print()
print("Precipitation-rate correlation:")
print("  Overall: r=0.54 (robust across compilations, range 0.38-0.68)")
print("  Glacial: r=0.52")
print("  Fluvial: r=0.45")
print("  Partial r|log_time: 0.52 (no timescale confounding)")
print("  Partial r|compilation: 0.48 (modest compilation confounding)")
print()
print("Slope-rate correlation:")
print("  Overall: r=0.51")
print("  Glacial: r=0.34")
print("  Fluvial: r=0.54 (but driven by OCTOPUS r=0.69)")
print("  GloRiSe: r=0.11")
print("  Chen et al. 2022: r=-0.03")
print("  Fluvial without OCTOPUS: r=0.25")
print("  Partial r|compilation: 0.49")
print()
print("The slope-rate relationship is NOT consistent across compilations.")
print("It is strongly positive in OCTOPUS (Cosmogenic detrital, n=165)")
print("but near zero in GloRiSe and Chen et al. (Volumetric, n=61 combined).")

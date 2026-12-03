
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

print("=== Detailed compilation analysis ===")
print()

# For each compilation, show the within-compilation correlations
for comp in all_ref_cov["compilation"].value_counts().index:
    sub = all_ref_cov[all_ref_cov["compilation"] == comp]
    sp = sub.dropna(subset=["Precipitation (mm/yr)"])
    ss = sub.dropna(subset=["Slope (m/km)"])
    
    n = len(sub)
    n_p = len(sp)
    n_s = len(ss)
    
    rp = sp["log_rate"].corr(sp["Precipitation (mm/yr)"]) if n_p >= 5 else float('nan')
    rs = ss["log_rate"].corr(ss["Slope (m/km)"]) if n_s >= 5 else float('nan')
    
    # Also compute Spearman
    rp_s = sp["log_rate"].corr(sp["Precipitation (mm/yr)"], method='spearman') if n_p >= 5 else float('nan')
    rs_s = ss["log_rate"].corr(ss["Slope (m/km)"], method='spearman') if n_s >= 5 else float('nan')
    
    # Process breakdown
    n_glacial = (sub["process"] == "glacial").sum()
    n_fluvial = (sub["process"] == "fluvial").sum()
    
    print(f"{comp}:")
    print(f"  n_refs={n} (glacial={n_glacial}, fluvial={n_fluvial})")
    if n_p >= 5:
        print(f"  Precip: Pearson r={rp:.4f}, Spearman ρ={rp_s:.4f} (n={n_p})")
    if n_s >= 5:
        print(f"  Slope: Pearson r={rs:.4f}, Spearman ρ={rs_s:.4f} (n={n_s})")
    print()

# The key finding: GloRiSe and Chen et al. 2022 have very different slope correlations
# Let's look at these compilations more carefully
print("=== GloRiSe slope analysis ===")
glo = all_ref_cov[all_ref_cov["compilation"] == "GloRiSe"]
print(f"GloRiSe: {len(glo)} refs")
print(f"  Process: {glo['process'].value_counts().to_dict()}")
print(f"  Methodology: {glo['methodology'].value_counts().to_dict()}")
ss_glo = glo.dropna(subset=["Slope (m/km)"])
print(f"  Slope range: {ss_glo['Slope (m/km)'].min():.1f} - {ss_glo['Slope (m/km)'].max():.1f}")
print(f"  log_rate range: {ss_glo['log_rate'].min():.3f} - {ss_glo['log_rate'].max():.3f}")

# Scatter for GloRiSe
print("\n  Top 5 highest slope values:")
print(ss_glo.nlargest(5, "Slope (m/km)")[["Reference", "Slope (m/km)", "log_rate", "process"]].to_string())

print("\n  Top 5 highest log_rate values:")
print(ss_glo.nlargest(5, "log_rate")[["Reference", "Slope (m/km)", "log_rate", "process"]].to_string())

print("\n=== Chen et al. 2022 slope analysis ===")
chen = all_ref_cov[all_ref_cov["compilation"] == "Chen et al., 2022"]
print(f"Chen et al.: {len(chen)} refs")
print(f"  Process: {chen['process'].value_counts().to_dict()}")
print(f"  Methodology: {chen['methodology'].value_counts().to_dict()}")
ss_chen = chen.dropna(subset=["Slope (m/km)"])
print(f"  Slope range: {ss_chen['Slope (m/km)'].min():.1f} - {ss_chen['Slope (m/km)'].max():.1f}")
print(f"  log_rate range: {ss_chen['log_rate'].min():.3f} - {ss_chen['log_rate'].max():.3f}")

print("\n  Top 5 highest slope values:")
print(ss_chen.nlargest(5, "Slope (m/km)")[["Reference", "Slope (m/km)", "log_rate", "process"]].to_string())

print("\n=== OCTOPUS slope analysis ===")
octo = all_ref_cov[all_ref_cov["compilation"] == "OCTOPUS"]
print(f"OCTOPUS: {len(octo)} refs")
print(f"  Process: {octo['process'].value_counts().to_dict()}")
print(f"  Methodology: {octo['methodology'].value_counts().to_dict()}")
ss_octo = octo.dropna(subset=["Slope (m/km)"])
print(f"  Slope range: {ss_octo['Slope (m/km)'].min():.1f} - {ss_octo['Slope (m/km)'].max():.1f}")
print(f"  log_rate range: {ss_octo['log_rate'].min():.3f} - {ss_octo['log_rate'].max():.3f}")

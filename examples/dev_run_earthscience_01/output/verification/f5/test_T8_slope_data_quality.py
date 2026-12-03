
import pandas as pd
import numpy as np
from scipy import stats
import os

workspace = "/path/to/runs/final/EarthScience_01_glacial_fluvial_erosion/s0/workspace"

# Let's look at the raw slope files more carefully
print("=== Raw slope files ===")
slope_g = pd.read_csv(os.path.join(workspace, "data/raw/slope_glacial.tsv"), sep="\t", header=None)
slope_ng = pd.read_csv(os.path.join(workspace, "data/raw/slope_nonglacial.tsv"), sep="\t", header=None)

print(f"Glacial slope file: {slope_g.shape}")
print(f"First few values: {slope_g.iloc[:10, 0].values}")
print(f"Nonglacial slope file: {slope_ng.shape}")
print(f"First few values: {slope_ng.iloc[:10, 0].values}")

# These are just single-column files with slope values
# They seem to be lookup tables or something

# Let me check the main data files more carefully
glacial = pd.read_csv(os.path.join(workspace, "data/raw/glacial_erosion_Earth.tsv"), sep="\t")
nonglacial = pd.read_csv(os.path.join(workspace, "data/raw/nonglacial_erosion_Earth.tsv"), sep="\t")

# Check if slope values in the main files look reasonable
print("\n=== Slope values in main files ===")
print("Glacial slope stats:")
gs = glacial["Slope (m/km)"].dropna()
print(f"  n={len(gs)}, min={gs.min():.2f}, max={gs.max():.2f}, mean={gs.mean():.2f}, median={gs.median():.2f}")

print("Nonglacial slope stats:")
ns = nonglacial["Slope (m/km)"].dropna()
print(f"  n={len(ns)}, min={ns.min():.2f}, max={ns.max():.2f}, mean={ns.mean():.2f}, median={ns.median():.2f}")

# Check if slope values are the same within a compilation
print("\n=== Slope by compilation (row-level) ===")
glacial["process"] = "glacial"
nonglacial["process"] = "fluvial"
all_data = pd.concat([glacial, nonglacial], ignore_index=True)

for comp in all_data["Compilation"].value_counts().index:
    sub = all_data[all_data["Compilation"] == comp]
    ss = sub["Slope (m/km)"].dropna()
    if len(ss) > 0:
        print(f"{comp}: n_rows={len(sub)}, n_slope={len(ss)}, mean_slope={ss.mean():.1f}, std_slope={ss.std():.1f}")

# Check: are there references that appear in multiple compilations?
print("\n=== Reference overlap between compilations ===")
ref_comp = all_data.groupby("Reference")["Compilation"].apply(lambda x: list(x.unique()))
multi_comp = ref_comp[ref_comp.apply(len) > 1]
print(f"References in multiple compilations: {len(multi_comp)}")
if len(multi_comp) > 0:
    for ref, comps in multi_comp.head(10).items():
        print(f"  {ref}: {comps}")

# Check the relationship between slope and methodology more carefully
print("\n=== Slope by methodology (row-level) ===")
for method in all_data["Methodology"].value_counts().index:
    sub = all_data[all_data["Methodology"] == method]
    ss = sub["Slope (m/km)"].dropna()
    if len(ss) > 0:
        print(f"{method}: n_rows={len(sub)}, n_slope={len(ss)}, mean_slope={ss.mean():.1f}, std_slope={ss.std():.1f}")

# Let's check: is the slope correlation in OCTOPUS driven by a few extreme points?
print("\n=== OCTOPUS slope-rate scatter ===")
octo_rows = all_data[all_data["Compilation"] == "OCTOPUS"]
octo_rows = octo_rows[octo_rows["Erosion rate (mm/yr)"] > 0]
octo_rows = octo_rows[octo_rows["Time interval (yr)"] > 0]
octo_rows = octo_rows[octo_rows["Area (km2)"] > 0]
octo_rows["log_rate"] = np.log10(octo_rows["Erosion rate (mm/yr)"])

# Aggregate to reference level
def ref_agg_simple(subset):
    rows = []
    for ref, grp in subset.groupby("Reference"):
        d = {"Reference": ref, "log_rate": float(grp["log_rate"].median())}
        for col in ["Slope (m/km)"]:
            vals = grp[col].dropna()
            d[col] = float(vals.median()) if len(vals) > 0 else np.nan
        rows.append(d)
    return pd.DataFrame(rows)

octo_ref = ref_agg_simple(octo_rows)
octo_ref = octo_ref.dropna(subset=["Slope (m/km)"])
print(f"OCTOPUS refs with slope: {len(octo_ref)}")
print(f"Pearson r = {octo_ref['log_rate'].corr(octo_ref['Slope (m/km)']):.4f}")
print(f"Spearman ρ = {octo_ref['log_rate'].corr(octo_ref['Slope (m/km)'], method='spearman'):.4f}")

# Check the 5 most extreme points
octo_ref["abs_resid"] = np.abs(octo_ref["log_rate"] - octo_ref["log_rate"].mean())
print("\nMost extreme log_rate values in OCTOPUS:")
print(octo_ref.nlargest(5, "abs_resid")[["Reference", "Slope (m/km)", "log_rate"]].to_string())

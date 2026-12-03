
import numpy as np
import pandas as pd
import os

WORKSPACE = os.environ.get("WORKSPACE", "/path/to/runs/final/EarthScience_01_glacial_fluvial_erosion/s0/workspace")

glacial = pd.read_csv(os.path.join(WORKSPACE, "data/raw/glacial_erosion_Earth.tsv"), sep="\t")
nonglacial = pd.read_csv(os.path.join(WORKSPACE, "data/raw/nonglacial_erosion_Earth.tsv"), sep="\t")
glacial["process"] = "glacial"
nonglacial["process"] = "fluvial"

keep = ["Reference", "Methodology", "Erosion rate (mm/yr)", "Time interval (yr)", "Area (km2)", "process"]
df = pd.concat([glacial[keep], nonglacial[keep]], ignore_index=True)

# Check Relief methodology
relief = df[df["Methodology"] == "Relief"]
print(f"Relief rows: {len(relief)}")
print(relief[["Reference", "Area (km2)", "Erosion rate (mm/yr)", "Time interval (yr)"]].to_string())

# Also check: what are the unique methodologies?
print(f"\nAll methodologies: {df['Methodology'].unique()}")

# Let me also check the Cosmogenic detrital within-methodology correlation more carefully
df_f = df[(df["Erosion rate (mm/yr)"] > 0) & (df["Time interval (yr)"] > 0) & (df["Area (km2)"] > 0)]
df_f["log_rate"] = np.log10(df_f["Erosion rate (mm/yr)"])
df_f["log_area"] = np.log10(df_f["Area (km2)"])

# Winsorize
mean_lr = df_f["log_rate"].mean()
std_lr = df_f["log_rate"].std()
df_f["log_rate"] = df_f["log_rate"].clip(mean_lr - 5 * std_lr, mean_lr + 5 * std_lr)

def ref_agg(subset):
    rows = []
    for ref, grp in subset.groupby("Reference"):
        rows.append({
            "Reference": ref,
            "log_rate": float(grp["log_rate"].median()),
            "log_area": float(grp["log_area"].median()),
            "methodology": list(grp["Methodology"].mode())[0],
        })
    return pd.DataFrame(rows)

all_ref = ref_agg(df_f)

# Detailed look at Cosmogenic detrital
cd = all_ref[all_ref["methodology"] == "Cosmogenic detrital"]
print(f"\nCosmogenic detrital (n={len(cd)}):")
print(f"  Pearson r = {cd['log_rate'].corr(cd['log_area']):.4f}")
print(f"  Spearman ρ = {cd['log_rate'].corr(cd['log_area'], method='spearman'):.4f}")

# Check if the Cosmogenic detrital correlation is driven by a few points
print(f"\n  Top 5 largest log_area in Cosmogenic detrital:")
print(cd.sort_values("log_area", ascending=False)[["Reference", "log_area", "log_rate"]].head(5))
print(f"  Bottom 5 smallest log_area in Cosmogenic detrital:")
print(cd.sort_values("log_area")[["Reference", "log_area", "log_rate"]].head(5))

# Volumetric detailed
vol = all_ref[all_ref["methodology"] == "Volumetric"]
print(f"\nVolumetric (n={len(vol)}):")
print(f"  Pearson r = {vol['log_rate'].corr(vol['log_area']):.4f}")
print(f"  Spearman ρ = {vol['log_rate'].corr(vol['log_area'], method='spearman'):.4f}")

# What about combining Cosmogenic detrital + Volumetric only (the two big groups)?
combined = pd.concat([cd, vol])
r_comb = combined["log_rate"].corr(combined["log_area"])
print(f"\nCosmogenic detrital + Volumetric combined (n={len(combined)}): r = {r_comb:.4f}")

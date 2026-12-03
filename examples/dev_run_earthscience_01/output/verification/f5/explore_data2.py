
import pandas as pd
import numpy as np
import os

workspace = "/path/to/runs/final/EarthScience_01_glacial_fluvial_erosion/s0/workspace"

glacial = pd.read_csv(os.path.join(workspace, "data/raw/glacial_erosion_Earth.tsv"), sep="\t")
nonglacial = pd.read_csv(os.path.join(workspace, "data/raw/nonglacial_erosion_Earth.tsv"), sep="\t")

print("=== Glacial data ===")
print(f"Rows: {len(glacial)}")
print(f"Precipitation missing: {glacial['Precipitation (mm/yr)'].isna().sum()} / {len(glacial)}")
print(f"Slope missing: {glacial['Slope (m/km)'].isna().sum()} / {len(glacial)}")
print(f"Unique References: {glacial['Reference'].nunique()}")

print("\n=== Nonglacial data ===")
print(f"Rows: {len(nonglacial)}")
print(f"Precipitation missing: {nonglacial['Precipitation (mm/yr)'].isna().sum()} / {len(nonglacial)}")
print(f"Slope missing: {nonglacial['Slope (m/km)'].isna().sum()} / {len(nonglacial)}")
print(f"Unique References: {nonglacial['Reference'].nunique()}")

# What the agent did
glacial["process"] = "glacial"
nonglacial["process"] = "fluvial"

keep = ["Reference", "Methodology", "Type", "Erosion rate (mm/yr)",
        "Time interval (yr)", "Area (km2)", "process"]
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

print(f"\nAfter filtering: {len(df)} rows, {df['Reference'].nunique()} unique refs")

# Covariate merge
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

print(f"\nAfter covariate filtering: {len(df2)} rows")
print(f"Precip non-missing: {df2['Precipitation (mm/yr)'].notna().sum()}")
print(f"Slope non-missing: {df2['Slope (m/km)'].notna().sum()}")

# Aggregate to Reference level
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
print(f"\nReference-level data: {len(all_ref_cov)} refs")
print(f"With precip: {all_ref_cov['Precipitation (mm/yr)'].notna().sum()}")
print(f"With slope: {all_ref_cov['Slope (m/km)'].notna().sum()}")
print(f"With both: {(all_ref_cov['Precipitation (mm/yr)'].notna() & all_ref_cov['Slope (m/km)'].notna()).sum()}")

# Correlations
sub_precip = all_ref_cov.dropna(subset=["Precipitation (mm/yr)"])
sub_slope = all_ref_cov.dropna(subset=["Slope (m/km)"])
print(f"\nPrecip correlation: n={len(sub_precip)}, r={sub_precip['log_rate'].corr(sub_precip['Precipitation (mm/yr)']):.4f}")
print(f"Slope correlation: n={len(sub_slope)}, r={sub_slope['log_rate'].corr(sub_slope['Slope (m/km)']):.4f}")

# Process breakdown
for proc in ["glacial", "fluvial"]:
    sub = all_ref_cov[all_ref_cov["process"] == proc]
    sp = sub.dropna(subset=["Precipitation (mm/yr)"])
    ss = sub.dropna(subset=["Slope (m/km)"])
    print(f"\n{proc}: n_refs={len(sub)}, precip_n={len(sp)}, slope_n={len(ss)}")
    if len(sp) >= 5:
        print(f"  Precip r={sp['log_rate'].corr(sp['Precipitation (mm/yr)']):.4f}")
    if len(ss) >= 5:
        print(f"  Slope r={ss['log_rate'].corr(ss['Slope (m/km)']):.4f}")

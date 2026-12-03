
import pandas as pd
import numpy as np
import os

WORKSPACE = "/path/to/runs/final/EarthScience_01_glacial_fluvial_erosion/s0/workspace"

glacial = pd.read_csv(os.path.join(WORKSPACE, "data/raw/glacial_erosion_Earth.tsv"), sep="\t")
nonglacial = pd.read_csv(os.path.join(WORKSPACE, "data/raw/nonglacial_erosion_Earth.tsv"), sep="\t")
glacial["process"] = "glacial"
nonglacial["process"] = "fluvial"

keep = ["Reference", "Methodology", "Type",
        "Erosion rate (mm/yr)", "Time interval (yr)", "Area (km2)", "process"]
df = pd.concat([glacial[keep], nonglacial[keep]], ignore_index=True)

# Quality filter (same as agent)
df = df[df["Erosion rate (mm/yr)"] > 0]
df = df[df["Time interval (yr)"] > 0]
df = df[df["Area (km2)"] > 0]

df["log_rate"] = np.log10(df["Erosion rate (mm/yr)"])
df["log_time"] = np.log10(df["Time interval (yr)"])
df["log_area"] = np.log10(df["Area (km2)"])

# Winsorize at ±5 SD
mean_lr = df["log_rate"].mean()
std_lr = df["log_rate"].std()
df["log_rate"] = df["log_rate"].clip(mean_lr - 5 * std_lr, mean_lr + 5 * std_lr)

print(f"Rows after filtering: {len(df)}")
print(f"Glacial rows: {(df['process']=='glacial').sum()}")
print(f"Fluvial rows: {(df['process']=='fluvial').sum()}")

# Reference-level aggregation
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
print(f"\nTotal references: {len(all_ref)}")
print(f"Glacial refs: {(all_ref['process']=='glacial').sum()}")
print(f"Fluvial refs: {(all_ref['process']=='fluvial').sum()}")

# Compute the gap
g = all_ref[all_ref["process"]=="glacial"]["log_rate"]
f = all_ref[all_ref["process"]=="fluvial"]["log_rate"]
gap = g.mean() - f.mean()
print(f"\nMean log_rate glacial: {g.mean():.3f}")
print(f"Mean log_rate fluvial: {f.mean():.3f}")
print(f"Gap (mean): {gap:.3f}")
print(f"Median log_rate glacial: {g.median():.3f}")
print(f"Median log_rate fluvial: {f.median():.3f}")
print(f"Gap (median): {g.median() - f.median():.3f}")
print(f"Median rate glacial (mm/yr): {10**g.median():.3f}")
print(f"Median rate fluvial (mm/yr): {10**f.median():.3f}")

# Check the agent's reported numbers
print("\n=== Agent's reported numbers ===")
print("mean_log_rate_glacial = -0.239")
print(f"Our mean_log_rate_glacial = {g.mean():.3f}")
print("mean_log_rate_fluvial = -1.27")
print(f"Our mean_log_rate_fluvial = {f.mean():.3f}")
print("log_rate_gap = 1.03")
print(f"Our log_rate_gap = {gap:.3f}")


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

# ── Timescale distributions ──────────────────────────────────────────────
print("=== Timescale distributions ===")
for proc in ["glacial", "fluvial"]:
    sub = all_ref[all_ref["process"] == proc]
    print(f"\n{proc} (n={len(sub)}):")
    print(f"  log_time: mean={sub['log_time'].mean():.2f}, median={sub['log_time'].median():.2f}")
    print(f"  Time (yr): median={10**sub['log_time'].median():.1e}, "
          f"Q1={10**sub['log_time'].quantile(0.25):.1e}, "
          f"Q3={10**sub['log_time'].quantile(0.75):.1e}")

# Timescale by methodology
print("\n=== Timescale by methodology and process ===")
for meth in ["Volumetric", "Cosmogenic detrital", "Cosmogenic surface"]:
    for proc in ["glacial", "fluvial"]:
        sub = all_ref[(all_ref["methodology"] == meth) & (all_ref["process"] == proc)]
        if len(sub) > 0:
            print(f"{meth:25s} {proc:10s}: n={len(sub):3d}, median_time={10**sub['log_time'].median():.1e}, "
                  f"mean_log_time={sub['log_time'].mean():.2f}, "
                  f"mean_log_rate={sub['log_rate'].mean():.2f}")

# ── The key question: is the gap real or methodological? ─────────────────
# Let's do a matched analysis: for each glacial reference, find the most similar 
# fluvial reference in terms of timescale and methodology, and compare

print("\n=== Matched analysis (by timescale bins within Volumetric) ===")
vol = all_ref[all_ref["methodology"] == "Volumetric"]
vol_g = vol[vol["process"] == "glacial"]
vol_f = vol[vol["process"] == "fluvial"]

# Match by log_time using nearest neighbor
from scipy.spatial import KDTree
tree = KDTree(vol_f[["log_time"]].values)
distances, indices = tree.query(vol_g[["log_time"]].values, k=1)
matched_f = vol_f.iloc[indices.flatten()]

print(f"Glacial Volumetric: n={len(vol_g)}, mean_log_rate={vol_g['log_rate'].mean():.3f}")
print(f"Matched Fluvial Volumetric: n={len(matched_f)}, mean_log_rate={matched_f['log_rate'].mean():.3f}")
print(f"Matched gap: {vol_g['log_rate'].mean() - matched_f['log_rate'].mean():.3f}")

# Check the matching quality
print(f"Glacial mean log_time: {vol_g['log_time'].mean():.3f}")
print(f"Matched fluvial mean log_time: {matched_f['log_time'].mean():.3f}")

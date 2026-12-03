
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
import os

WORKSPACE = "/path/to/runs/final/EarthScience_01_glacial_fluvial_erosion/s0/workspace"

# ── Load data ──────────────────────────────────────────────────────────────
glacial = pd.read_csv(os.path.join(WORKSPACE, "data/raw/glacial_erosion_Earth.tsv"), sep="\t")
nonglacial = pd.read_csv(os.path.join(WORKSPACE, "data/raw/nonglacial_erosion_Earth.tsv"), sep="\t")
glacial["process"] = "glacial"
nonglacial["process"] = "fluvial"

keep = ["Reference", "Methodology", "Erosion rate (mm/yr)", "Time interval (yr)", "Area (km2)", "process"]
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
            "process": list(grp["process"].mode())[0] if len(grp["process"].mode()) > 0 else "unknown",
            "methodology": list(grp["Methodology"].mode())[0] if len(grp["Methodology"].mode()) > 0 else "unknown",
        })
    return pd.DataFrame(rows)

all_ref = ref_agg(df)

# Focus on Volumetric
print("=" * 70)
print("INVESTIGATING VOLUMETRIC METHODOLOGY")
print("=" * 70)

g_vol = all_ref[(all_ref["process"] == "glacial") & (all_ref["methodology"] == "Volumetric")]
f_vol = all_ref[(all_ref["process"] == "fluvial") & (all_ref["methodology"] == "Volumetric")]

print(f"\nGlacial Volumetric: n={len(g_vol)}")
print(f"  log_rate range: [{g_vol['log_rate'].min():.2f}, {g_vol['log_rate'].max():.2f}]")
print(f"  log_time range: [{g_vol['log_time'].min():.2f}, {g_vol['log_time'].max():.2f}]")
print(f"  Pearson r = {pearsonr(g_vol['log_rate'], g_vol['log_time'])[0]:.4f}")

print(f"\nFluvial Volumetric: n={len(f_vol)}")
print(f"  log_rate range: [{f_vol['log_rate'].min():.2f}, {f_vol['log_rate'].max():.2f}]")
print(f"  log_time range: [{f_vol['log_time'].min():.2f}, {f_vol['log_time'].max():.2f}]")
print(f"  Pearson r = {pearsonr(f_vol['log_rate'], f_vol['log_time'])[0]:.4f}")

# The fluvial Volumetric has positive correlation - that's very unusual for Sadler effect
# Let's look at the data
print("\n\nFluvial Volumetric references (sorted by log_time):")
f_vol_sorted = f_vol.sort_values("log_time")
for _, row in f_vol_sorted.iterrows():
    print(f"  {row['Reference'][:40]:40s} log_time={row['log_time']:6.2f}  log_rate={row['log_rate']:6.2f}")

# Check if there are any extreme points driving the positive correlation
print("\n\nGlacial Volumetric references (sorted by log_time):")
g_vol_sorted = g_vol.sort_values("log_time")
for _, row in g_vol_sorted.iterrows():
    print(f"  {row['Reference'][:40]:40s} log_time={row['log_time']:6.2f}  log_rate={row['log_rate']:6.2f}")

# ── Check timescale ranges ────────────────────────────────────────────────
print("\n\n" + "=" * 70)
print("TIMESCALE RANGE COMPARISON")
print("=" * 70)

for proc in ["glacial", "fluvial"]:
    sub = all_ref[all_ref["process"] == proc]
    print(f"\n{proc} (n={len(sub)}):")
    print(f"  log_time range: [{sub['log_time'].min():.2f}, {sub['log_time'].max():.2f}]")
    print(f"  log_time mean±SD: {sub['log_time'].mean():.2f} ± {sub['log_time'].std():.2f}")
    print(f"  log_rate range: [{sub['log_rate'].min():.2f}, {sub['log_rate'].max():.2f}]")
    print(f"  log_rate mean±SD: {sub['log_rate'].mean():.2f} ± {sub['log_rate'].std():.2f}")
    
    for meth, grp in sub.groupby("methodology"):
        if len(grp) >= 3:
            print(f"  {meth} (n={len(grp)}):")
            print(f"    log_time: [{grp['log_time'].min():.2f}, {grp['log_time'].max():.2f}], mean={grp['log_time'].mean():.2f}")
            print(f"    log_rate: [{grp['log_rate'].min():.2f}, {grp['log_rate'].max():.2f}], mean={grp['log_rate'].mean():.2f}")

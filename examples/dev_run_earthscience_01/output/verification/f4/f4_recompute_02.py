
import numpy as np
import pandas as pd
from scipy import stats
import os

WORKSPACE = os.environ.get("WORKSPACE", "/path/to/runs/final/EarthScience_01_glacial_fluvial_erosion/s0/workspace")

# Load data
glacial = pd.read_csv(os.path.join(WORKSPACE, "data/raw/glacial_erosion_Earth.tsv"), sep="\t")
nonglacial = pd.read_csv(os.path.join(WORKSPACE, "data/raw/nonglacial_erosion_Earth.tsv"), sep="\t")
glacial["process"] = "glacial"
nonglacial["process"] = "fluvial"

keep = ["Reference", "Methodology", "Type", "Erosion rate (mm/yr)",
        "Time interval (yr)", "Area (km2)", "process"]
df = pd.concat([glacial[keep], nonglacial[keep]], ignore_index=True)
print(f"Total rows: {len(df)}")
print(f"Rows with Area>0: {(df['Area (km2)'] > 0).sum()}")
print(f"Rows with Rate>0: {(df['Erosion rate (mm/yr)'] > 0).sum()}")
print(f"Rows with Time>0: {(df['Time interval (yr)'] > 0).sum()}")

# Apply same filters as agent
df = df[df["Erosion rate (mm/yr)"] > 0]
df = df[df["Time interval (yr)"] > 0]
df = df[df["Area (km2)"] > 0]
print(f"After filtering: {len(df)} rows")

df["log_rate"] = np.log10(df["Erosion rate (mm/yr)"])
df["log_time"] = np.log10(df["Time interval (yr)"])
df["log_area"] = np.log10(df["Area (km2)"])

# Winsorize
mean_lr = df["log_rate"].mean()
std_lr = df["log_rate"].std()
df["log_rate"] = df["log_rate"].clip(mean_lr - 5 * std_lr, mean_lr + 5 * std_lr)

# Reference-level aggregation
def ref_agg(subset):
    rows = []
    for ref, grp in subset.groupby("Reference"):
        rows.append({
            "Reference": ref,
            "log_rate": float(grp["log_rate"].median()),
            "log_time": float(grp["log_time"].median()),
            "log_area": float(grp["log_area"].median()),
            "process": list(grp["process"].mode())[0],
            "methodology": list(grp["Methodology"].mode())[0],
            "n_rows": len(grp),
        })
    return pd.DataFrame(rows)

all_ref = ref_agg(df)
print(f"\nNumber of references: {len(all_ref)}")
print(f"Glacial refs: {(all_ref['process']=='glacial').sum()}")
print(f"Fluvial refs: {(all_ref['process']=='fluvial').sum()}")

# Pearson r
r_pearson = all_ref["log_rate"].corr(all_ref["log_area"])
r_spearman = all_ref["log_rate"].corr(all_ref["log_area"], method="spearman")
print(f"\nPearson r (log_rate vs log_area): {r_pearson:.4f}")
print(f"Spearman ρ: {r_spearman:.4f}")

# Within-process
for proc in ["glacial", "fluvial"]:
    sub = all_ref[all_ref["process"] == proc]
    r = sub["log_rate"].corr(sub["log_area"])
    print(f"  {proc}: r = {r:.4f} (n={len(sub)})")

# Partial correlation controlling for log_time
from scipy.stats import pearsonr
sub = all_ref.dropna(subset=["log_rate", "log_area", "log_time"])
r_ya = pearsonr(sub["log_rate"], sub["log_area"])[0]
r_yt = pearsonr(sub["log_rate"], sub["log_time"])[0]
r_at = pearsonr(sub["log_area"], sub["log_time"])[0]
denom = ((1 - r_yt**2) * (1 - r_at**2))**0.5
partial_r = (r_ya - r_yt * r_at) / denom if denom != 0 else 0
print(f"\nPartial r (controlling log_time): {partial_r:.4f}")

# Check: what's the correlation between log_area and log_time?
print(f"Correlation log_area vs log_time: {r_at:.4f}")

# Methodology breakdown
print("\n--- Methodology distribution ---")
print(all_ref["methodology"].value_counts())

# Check: methodology vs area
print("\n--- Median log_area by methodology ---")
for meth, grp in all_ref.groupby("methodology"):
    print(f"  {meth}: median log_area={grp['log_area'].median():.3f}, n={len(grp)}")

# Check: methodology vs rate
print("\n--- Median log_rate by methodology ---")
for meth, grp in all_ref.groupby("methodology"):
    print(f"  {meth}: median log_rate={grp['log_rate'].median():.3f}, n={len(grp)}")

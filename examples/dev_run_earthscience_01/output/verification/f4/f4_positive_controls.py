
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
df = df[(df["Erosion rate (mm/yr)"] > 0) & (df["Time interval (yr)"] > 0) & (df["Area (km2)"] > 0)]

df["log_rate"] = np.log10(df["Erosion rate (mm/yr)"])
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
            "log_area": float(grp["log_area"].median()),
            "methodology": list(grp["Methodology"].mode())[0],
        })
    return pd.DataFrame(rows)

all_ref = ref_agg(df)

# ============================================================
# Positive control for T1: Create synthetic data where overall 
# correlation is driven by methodology differences
# ============================================================
print("="*60)
print("POSITIVE CONTROL for T1")
print("="*60)

np.random.seed(123)
synth = all_ref.copy()
# Shuffle log_area within each methodology to break within-group correlation
for meth in synth["methodology"].unique():
    mask = synth["methodology"] == meth
    idx = synth.index[mask]
    synth.loc[idx, "log_area"] = np.random.permutation(synth.loc[idx, "log_area"].values)

r_synth = synth["log_rate"].corr(synth["log_area"])
print(f"Synthetic data (within-method shuffled) overall r = {r_synth:.4f}")

# Within-methodology correlations should be ~0
print("Within-methodology correlations:")
for meth in synth["methodology"].unique():
    sub = synth[synth["methodology"] == meth]
    if len(sub) >= 5:
        r = sub["log_rate"].corr(sub["log_area"])
        print(f"  {meth}: r = {r:.4f}")

# Methodology-stratified permutation on synthetic data
n_perm = 10000
count_extreme = 0
for i in range(n_perm):
    permuted = synth.copy()
    for meth in permuted["methodology"].unique():
        mask = permuted["methodology"] == meth
        idx = permuted.index[mask]
        permuted.loc[idx, "log_area"] = np.random.permutation(permuted.loc[idx, "log_area"].values)
    r_perm = permuted["log_rate"].corr(permuted["log_area"])
    if r_perm >= r_synth:
        count_extreme += 1
p_synth = (count_extreme + 1) / (n_perm + 1)
print(f"Methodology-stratified permutation p-value: {p_synth:.4f}")
print(f"(Should be > 0.05 if the test correctly identifies methodology-driven correlation)")

# ============================================================
# Positive control for T2: Create data where correlation is driven by 5 extreme points
# ============================================================
print("\n" + "="*60)
print("POSITIVE CONTROL for T2")
print("="*60)

np.random.seed(456)
# Take the real data, add 5 extreme points that create a correlation
extreme = pd.DataFrame({
    "Reference": ["Extreme1", "Extreme2", "Extreme3", "Extreme4", "Extreme5"],
    "log_rate": [-4.0, -3.0, -2.0, -1.0, 0.0],
    "log_area": [-8.0, -6.0, -4.0, -2.0, 0.0],
    "methodology": ["Fake"] * 5
})
data_with_extreme = pd.concat([all_ref[["Reference", "log_rate", "log_area", "methodology"]], extreme], ignore_index=True)
r_with = data_with_extreme["log_rate"].corr(data_with_extreme["log_area"])
print(f"Data with 5 extreme points: overall r = {r_with:.4f}")

# Remove the 5 extreme points
no_extreme = data_with_extreme[~data_with_extreme["Reference"].str.startswith("Extreme")]
r_without = no_extreme["log_rate"].corr(no_extreme["log_area"])
print(f"Without 5 extreme points: r = {r_without:.4f}")
print(f"(Should drop to near the original value of ~0.23)")

print("\n" + "="*60)
print("POSITIVE CONTROL for T3")
print("="*60)
# Already done above - the synthetic data shows the stratified permutation 
# correctly identifies methodology-driven correlation as non-significant
print("Already demonstrated above: methodology-stratified permutation")
print(f"gives p = {p_synth:.4f} for synthetic methodology-driven data.")

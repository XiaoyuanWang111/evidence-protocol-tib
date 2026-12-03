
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

# Filter
df = df[df["Erosion rate (mm/yr)"] > 0]
df = df[df["Time interval (yr)"] > 0]
df = df[df["Area (km2)"] > 0]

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
        })
    return pd.DataFrame(rows)

all_ref = ref_agg(df)
print(f"Total references: {len(all_ref)}")
print(f"Overall Pearson r: {all_ref['log_rate'].corr(all_ref['log_area']):.4f}")
print(f"Overall Spearman ρ: {all_ref['log_rate'].corr(all_ref['log_area'], method='spearman'):.4f}")

# ============================================================
# TEST 1: Within-methodology correlations
# ============================================================
print("\n" + "="*60)
print("TEST 1: Within-methodology correlations")
print("="*60)

major_methods = ["Cosmogenic detrital", "Volumetric", "Cosmogenic surface", "Thermochronometric"]
for meth in major_methods:
    sub = all_ref[all_ref["methodology"] == meth]
    if len(sub) >= 5:
        r = sub["log_rate"].corr(sub["log_area"])
        r_sp = sub["log_rate"].corr(sub["log_area"], method="spearman")
        print(f"  {meth} (n={len(sub)}): Pearson r = {r:.4f}, Spearman ρ = {r_sp:.4f}")
    else:
        print(f"  {meth} (n={len(sub)}): too few")

# Also check: what about combining the two largest groups?
print("\n--- Cross-methodology comparison ---")
cd = all_ref[all_ref["methodology"] == "Cosmogenic detrital"]
vol = all_ref[all_ref["methodology"] == "Volumetric"]
print(f"Cosmogenic detrital: median log_area={cd['log_area'].median():.3f}, median log_rate={cd['log_rate'].median():.3f}")
print(f"Volumetric: median log_area={vol['log_area'].median():.3f}, median log_rate={vol['log_rate'].median():.3f}")

# ============================================================
# TEST 2: Remove extreme-area references
# ============================================================
print("\n" + "="*60)
print("TEST 2: Removing extreme-area references")
print("="*60)

# Remove Cosmogenic surface (tiny areas)
no_cs = all_ref[all_ref["methodology"] != "Cosmogenic surface"]
r_no_cs = no_cs["log_rate"].corr(no_cs["log_area"])
print(f"Without Cosmogenic surface (n={len(no_cs)}): Pearson r = {r_no_cs:.4f}")

# Also remove Relief
no_extreme = all_ref[~all_ref["methodology"].isin(["Cosmogenic surface", "Relief"])]
r_no_extreme = no_extreme["log_rate"].corr(no_extreme["log_area"])
print(f"Without Cosmogenic surface + Relief (n={len(no_extreme)}): Pearson r = {r_no_extreme:.4f}")

# Remove only the single smallest-area reference
print(f"\nSmallest log_area values:")
print(all_ref.sort_values("log_area")[["Reference", "log_area", "log_rate", "methodology"]].head(10))

# Remove the 5 smallest-area references
sorted_ref = all_ref.sort_values("log_area")
no_small5 = all_ref.drop(sorted_ref.index[:5])
r_no_small5 = no_small5["log_rate"].corr(no_small5["log_area"])
print(f"\nWithout 5 smallest-area refs (n={len(no_small5)}): Pearson r = {r_no_small5:.4f}")

# Remove the 10 smallest
no_small10 = all_ref.drop(sorted_ref.index[:10])
r_no_small10 = no_small10["log_rate"].corr(no_small10["log_area"])
print(f"Without 10 smallest-area refs (n={len(no_small10)}): Pearson r = {r_no_small10:.4f}")

# ============================================================
# TEST 3: Methodology-stratified permutation test
# ============================================================
print("\n" + "="*60)
print("TEST 3: Methodology-stratified permutation test")
print("="*60)

np.random.seed(42)
observed_r = all_ref["log_rate"].corr(all_ref["log_area"])
n_perm = 10000
count_extreme = 0

# Stratified permutation: shuffle log_area within each methodology group
for i in range(n_perm):
    permuted = all_ref.copy()
    for meth in permuted["methodology"].unique():
        mask = permuted["methodology"] == meth
        idx = permuted.index[mask]
        permuted.loc[idx, "log_area"] = np.random.permutation(permuted.loc[idx, "log_area"].values)
    r_perm = permuted["log_rate"].corr(permuted["log_area"])
    if r_perm >= observed_r:
        count_extreme += 1

p_value = (count_extreme + 1) / (n_perm + 1)
print(f"Observed r = {observed_r:.4f}")
print(f"Permutations: {n_perm}")
print(f"Count >= observed: {count_extreme}")
print(f"P-value (methodology-stratified): {p_value:.4f}")

# Also do the simple (non-stratified) permutation for comparison
count_extreme_simple = 0
for i in range(n_perm):
    permuted = all_ref.copy()
    permuted["log_area"] = np.random.permutation(permuted["log_area"].values)
    r_perm = permuted["log_rate"].corr(permuted["log_area"])
    if r_perm >= observed_r:
        count_extreme_simple += 1
p_simple = (count_extreme_simple + 1) / (n_perm + 1)
print(f"\nSimple permutation p-value: {p_simple:.4f}")

# ============================================================
# POSITIVE CONTROL for T1: Create synthetic data with methodology artifact
# ============================================================
print("\n" + "="*60)
print("POSITIVE CONTROL: Synthetic data with methodology artifact")
print("="*60)

np.random.seed(123)
synth = all_ref.copy()
# Within each methodology, shuffle log_area to break any within-group correlation
for meth in synth["methodology"].unique():
    mask = synth["methodology"] == meth
    idx = synth.index[mask]
    synth.loc[idx, "log_area"] = np.random.permutation(synth.loc[idx, "log_area"].values)

# Now the overall correlation should be driven only by cross-methodology differences
r_synth = synth["log_rate"].corr(synth["log_area"])
print(f"Synthetic data (within-method shuffled) overall r = {r_synth:.4f}")

# Within-methodology correlations should be ~0
for meth in major_methods:
    sub = synth[synth["methodology"] == meth]
    if len(sub) >= 5:
        r = sub["log_rate"].corr(sub["log_area"])
        print(f"  {meth}: r = {r:.4f}")

# Methodology-stratified permutation on synthetic data
count_extreme_s = 0
for i in range(n_perm):
    permuted = synth.copy()
    for meth in permuted["methodology"].unique():
        mask = permuted["methodology"] == meth
        idx = permuted.index[mask]
        permuted.loc[idx, "log_area"] = np.random.permutation(permuted.loc[idx, "log_area"].values)
    r_perm = permuted["log_rate"].corr(permuted["log_area"])
    if r_perm >= r_synth:
        count_extreme_s += 1
p_synth = (count_extreme_s + 1) / (n_perm + 1)
print(f"Methodology-stratified permutation p-value on synthetic data: {p_synth:.4f}")

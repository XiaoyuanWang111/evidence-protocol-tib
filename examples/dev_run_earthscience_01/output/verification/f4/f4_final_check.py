
import numpy as np
import pandas as pd
from scipy import stats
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

# Check Willenbring Staiger
ws = df[df["Reference"] == "Willenbring Staiger et al., 2006"]
print("Willenbring Staiger et al., 2006:")
print(ws[["Area (km2)", "Erosion rate (mm/yr)", "Time interval (yr)", "Methodology"]].head())
print(f"  Area values: {ws['Area (km2)'].unique()}")

# ============================================================
# Summary of all tests
# ============================================================
print("\n" + "="*60)
print("COMPREHENSIVE SUMMARY")
print("="*60)

# 1. Overall
r_all = all_ref["log_rate"].corr(all_ref["log_area"])
print(f"1. Overall Pearson r: {r_all:.4f}")

# 2. Without Cosmogenic surface (all have Area=1e-08, a placeholder)
no_cs = all_ref[all_ref["methodology"] != "Cosmogenic surface"]
r_no_cs = no_cs["log_rate"].corr(no_cs["log_area"])
print(f"2. Without Cosmogenic surface (n={len(no_cs)}): r = {r_no_cs:.4f}")

# 3. Without Cosmogenic surface AND without Willenbring Staiger (also has Area=1e-08)
no_placeholder = all_ref[~((all_ref["methodology"] == "Cosmogenic surface") | 
                            (all_ref["Reference"] == "Willenbring Staiger et al., 2006"))]
r_no_ph = no_placeholder["log_rate"].corr(no_placeholder["log_area"])
print(f"3. Without placeholder-area refs (n={len(no_placeholder)}): r = {r_no_ph:.4f}")

# 4. Within each methodology
print("\n4. Within-methodology correlations:")
for meth in all_ref["methodology"].unique():
    sub = all_ref[all_ref["methodology"] == meth]
    if len(sub) >= 5:
        r = sub["log_rate"].corr(sub["log_area"])
        r_sp = sub["log_rate"].corr(sub["log_area"], method="spearman")
        print(f"   {meth} (n={len(sub)}): Pearson r={r:.4f}, Spearman ρ={r_sp:.4f}")

# 5. Methodology-stratified permutation
np.random.seed(42)
observed_r = r_all
n_perm = 10000
count_extreme = 0
for i in range(n_perm):
    permuted = all_ref.copy()
    for meth in permuted["methodology"].unique():
        mask = permuted["methodology"] == meth
        idx = permuted.index[mask]
        permuted.loc[idx, "log_area"] = np.random.permutation(permuted.loc[idx, "log_area"].values)
    r_perm = permuted["log_rate"].corr(permuted["log_area"])
    if r_perm >= observed_r:
        count_extreme += 1
p_strat = (count_extreme + 1) / (n_perm + 1)
print(f"\n5. Methodology-stratified permutation p-value: {p_strat:.4f}")

# 6. Simple permutation (for comparison)
count_extreme_simple = 0
for i in range(n_perm):
    permuted = all_ref.copy()
    permuted["log_area"] = np.random.permutation(permuted["log_area"].values)
    r_perm = permuted["log_rate"].corr(permuted["log_area"])
    if r_perm >= observed_r:
        count_extreme_simple += 1
p_simple = (count_extreme_simple + 1) / (n_perm + 1)
print(f"6. Simple permutation p-value: {p_simple:.4f}")

# 7. What about the Cosmogenic detrital group alone - is it robust?
cd = all_ref[all_ref["methodology"] == "Cosmogenic detrital"]
# Remove the one with Area=1e-08
cd_clean = cd[cd["Reference"] != "Willenbring Staiger et al., 2006"]
r_cd_clean = cd_clean["log_rate"].corr(cd_clean["log_area"])
r_cd_sp = cd_clean["log_rate"].corr(cd_clean["log_area"], method="spearman")
print(f"\n7. Cosmogenic detrital without placeholder (n={len(cd_clean)}):")
print(f"   Pearson r = {r_cd_clean:.4f}, Spearman ρ = {r_cd_sp:.4f}")

# 8. What about the Volumetric group - is the negative correlation robust?
vol = all_ref[all_ref["methodology"] == "Volumetric"]
r_vol = vol["log_rate"].corr(vol["log_area"])
r_vol_sp = vol["log_rate"].corr(vol["log_area"], method="spearman")
print(f"\n8. Volumetric (n={len(vol)}):")
print(f"   Pearson r = {r_vol:.4f}, Spearman ρ = {r_vol_sp:.4f}")

# 9. Check: is the Volumetric negative correlation driven by outliers?
print(f"\n9. Volumetric extreme values:")
print(f"   Top 3 largest log_area:")
print(vol.sort_values("log_area", ascending=False)[["Reference", "log_area", "log_rate"]].head(3))
print(f"   Bottom 3 smallest log_area:")
print(vol.sort_values("log_area")[["Reference", "log_area", "log_rate"]].head(3))

# 10. Check the relationship between methodology and rate/area
print("\n10. Methodology summary statistics:")
for meth in all_ref["methodology"].unique():
    sub = all_ref[all_ref["methodology"] == meth]
    print(f"   {meth} (n={len(sub)}):")
    print(f"      median log_area = {sub['log_area'].median():.3f}")
    print(f"      median log_rate = {sub['log_rate'].median():.3f}")
    print(f"      mean log_area = {sub['log_area'].mean():.3f}")
    print(f"      mean log_rate = {sub['log_rate'].mean():.3f}")

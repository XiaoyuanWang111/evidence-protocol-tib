
import pandas as pd
import numpy as np
from scipy import stats
from sklearn.linear_model import LinearRegression
import os

workspace = "/path/to/runs/final/EarthScience_01_glacial_fluvial_erosion/s0/workspace"

glacial = pd.read_csv(os.path.join(workspace, "data/raw/glacial_erosion_Earth.tsv"), sep="\t")
nonglacial = pd.read_csv(os.path.join(workspace, "data/raw/nonglacial_erosion_Earth.tsv"), sep="\t")
glacial["process"] = "glacial"
nonglacial["process"] = "fluvial"

keep2 = ["Reference", "Erosion rate (mm/yr)", "Time interval (yr)", "Area (km2)",
         "Precipitation (mm/yr)", "Slope (m/km)", "process", "Methodology", "Compilation"]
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

def ref_agg_cov(subset):
    rows = []
    for ref, grp in subset.groupby("Reference"):
        d = {"Reference": ref, "log_rate": float(grp["log_rate"].median()),
             "log_time": float(grp["log_time"].median()),
             "process": list(grp["process"].mode())[0],
             "methodology": list(grp["Methodology"].mode())[0],
             "compilation": list(grp["Compilation"].mode())[0]}
        for col in ["Precipitation (mm/yr)", "Slope (m/km)"]:
            vals = grp[col].dropna()
            d[col] = float(vals.median()) if len(vals) > 0 else np.nan
        rows.append(d)
    return pd.DataFrame(rows)

all_ref_cov = ref_agg_cov(df2)

print("=== Controlling for compilation ===")
print()

# Partial correlation controlling for compilation
sub_both = all_ref_cov.dropna(subset=["Precipitation (mm/yr)", "Slope (m/km)"])
# One-hot encode compilation (keep only compilations with >=5 refs)
comp_counts = sub_both["compilation"].value_counts()
major_comps = comp_counts[comp_counts >= 5].index
sub_major = sub_both[sub_both["compilation"].isin(major_comps)].copy()
print(f"Subset with major compilations: {len(sub_major)} refs")
print(f"Compilations: {list(sub_major['compilation'].value_counts().index)}")

comp_dummies = pd.get_dummies(sub_major["compilation"], prefix="comp")

def partial_corr_multiple(x, y, Z):
    reg_x = LinearRegression().fit(Z, x)
    res_x = x - reg_x.predict(Z)
    reg_y = LinearRegression().fit(Z, y)
    res_y = y - reg_y.predict(Z)
    return stats.pearsonr(res_x, res_y)[0]

Z = comp_dummies.values
x_r = sub_major["log_rate"].values
y_p = sub_major["Precipitation (mm/yr)"].values
y_s = sub_major["Slope (m/km)"].values

r_precip_raw = stats.pearsonr(x_r, y_p)[0]
r_slope_raw = stats.pearsonr(x_r, y_s)[0]
r_precip_comp = partial_corr_multiple(x_r, y_p, Z)
r_slope_comp = partial_corr_multiple(x_r, y_s, Z)

print(f"\nPrecipitation:")
print(f"  Raw r = {r_precip_raw:.4f}")
print(f"  Partial r | compilation = {r_precip_comp:.4f}")
print(f"  Reduction: {(1 - r_precip_comp/r_precip_raw)*100:.1f}%")

print(f"\nSlope:")
print(f"  Raw r = {r_slope_raw:.4f}")
print(f"  Partial r | compilation = {r_slope_comp:.4f}")
print(f"  Reduction: {(1 - r_slope_comp/r_slope_raw)*100:.1f}%")

# Also control for both compilation AND methodology
print("\n--- Controlling for compilation + methodology ---")
Z2 = np.column_stack([Z, pd.get_dummies(sub_major["methodology"], prefix="method").values])
r_precip_both = partial_corr_multiple(x_r, y_p, Z2)
r_slope_both = partial_corr_multiple(x_r, y_s, Z2)
print(f"Precip partial r | comp + method = {r_precip_both:.4f}")
print(f"Slope partial r | comp + method = {r_slope_both:.4f}")

# ── Check: what if we only look at fluvial data (the largest compilation)? ──
print("\n=== Fluvial-only analysis ===")
fluvial = all_ref_cov[all_ref_cov["process"] == "fluvial"]
print(f"Fluvial refs: {len(fluvial)}")

# Within fluvial, by compilation
for comp in ["OCTOPUS", "GloRiSe", "Chen et al., 2022"]:
    sub = fluvial[fluvial["compilation"] == comp]
    sp = sub.dropna(subset=["Precipitation (mm/yr)"])
    ss = sub.dropna(subset=["Slope (m/km)"])
    rp = sp["log_rate"].corr(sp["Precipitation (mm/yr)"]) if len(sp) >= 5 else float('nan')
    rs = ss["log_rate"].corr(ss["Slope (m/km)"]) if len(ss) >= 5 else float('nan')
    print(f"  {comp} (n={len(sub)}): precip r={rp:.4f}, slope r={rs:.4f}")

# Pooled fluvial
sp_f = fluvial.dropna(subset=["Precipitation (mm/yr)"])
ss_f = fluvial.dropna(subset=["Slope (m/km)"])
print(f"\n  All fluvial (n={len(fluvial)}): precip r={sp_f['log_rate'].corr(sp_f['Precipitation (mm/yr)']):.4f}, slope r={ss_f['log_rate'].corr(ss_f['Slope (m/km)']):.4f}")

# ── Check: what if we remove OCTOPUS? ──
print("\n=== Without OCTOPUS ===")
no_octo = all_ref_cov[all_ref_cov["compilation"] != "OCTOPUS"]
sp_no = no_octo.dropna(subset=["Precipitation (mm/yr)"])
ss_no = no_octo.dropna(subset=["Slope (m/km)"])
print(f"Refs without OCTOPUS: {len(no_octo)}")
print(f"Precip r = {sp_no['log_rate'].corr(sp_no['Precipitation (mm/yr)']):.4f} (n={len(sp_no)})")
print(f"Slope r = {ss_no['log_rate'].corr(ss_no['Slope (m/km)']):.4f} (n={len(ss_no)})")

# Without OCTOPUS, within fluvial
no_octo_fluvial = no_octo[no_octo["process"] == "fluvial"]
sp_nof = no_octo_fluvial.dropna(subset=["Precipitation (mm/yr)"])
ss_nof = no_octo_fluvial.dropna(subset=["Slope (m/km)"])
print(f"\nFluvial without OCTOPUS (n={len(no_octo_fluvial)}):")
print(f"Precip r = {sp_nof['log_rate'].corr(sp_nof['Precipitation (mm/yr)']):.4f} (n={len(sp_nof)})")
print(f"Slope r = {ss_nof['log_rate'].corr(ss_nof['Slope (m/km)']):.4f} (n={len(ss_nof)})")

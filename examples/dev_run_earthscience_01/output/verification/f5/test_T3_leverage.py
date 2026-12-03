
import pandas as pd
import numpy as np
from scipy import stats
import os

workspace = "/path/to/runs/final/EarthScience_01_glacial_fluvial_erosion/s0/workspace"

glacial = pd.read_csv(os.path.join(workspace, "data/raw/glacial_erosion_Earth.tsv"), sep="\t")
nonglacial = pd.read_csv(os.path.join(workspace, "data/raw/nonglacial_erosion_Earth.tsv"), sep="\t")
glacial["process"] = "glacial"
nonglacial["process"] = "fluvial"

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

print("=== T3: Leverage analysis ===")

# ── Leave-one-out for precipitation ──
sub_p = all_ref_cov.dropna(subset=["Precipitation (mm/yr)"]).reset_index(drop=True)
loo_precip = []
for i in range(len(sub_p)):
    loo = sub_p.drop(i)
    r = loo["log_rate"].corr(loo["Precipitation (mm/yr)"])
    loo_precip.append(r)
loo_precip = np.array(loo_precip)

print(f"\nPrecipitation leave-one-out:")
print(f"  Full r = {sub_p['log_rate'].corr(sub_p['Precipitation (mm/yr)']):.4f}")
print(f"  LOO min = {loo_precip.min():.4f}")
print(f"  LOO max = {loo_precip.max():.4f}")
print(f"  LOO mean = {loo_precip.mean():.4f}")
print(f"  LOO std = {loo_precip.std():.4f}")
print(f"  All > 0.3: {np.all(loo_precip > 0.3)}")
print(f"  All > 0.4: {np.all(loo_precip > 0.4)}")

# Which reference has the most influence?
sub_p_with_ref = sub_p.copy()
sub_p_with_ref["loo_minus"] = loo_precip
influence = sub_p_with_ref.copy()
influence["loo_r"] = loo_precip
full_r = sub_p["log_rate"].corr(sub_p["Precipitation (mm/yr)"])
influence["delta"] = full_r - loo_precip
top_influential = influence.iloc[np.argsort(np.abs(influence["delta"]))[-5:]]
print(f"\n  Most influential references (precip):")
for _, row in top_influential.iterrows():
    print(f"    {row['Reference']}: delta={row['delta']:.4f}, loo_r={row['loo_r']:.4f}")

# ── Leave-one-out for slope ──
sub_s = all_ref_cov.dropna(subset=["Slope (m/km)"]).reset_index(drop=True)
loo_slope = []
for i in range(len(sub_s)):
    loo = sub_s.drop(i)
    r = loo["log_rate"].corr(loo["Slope (m/km)"])
    loo_slope.append(r)
loo_slope = np.array(loo_slope)

print(f"\nSlope leave-one-out:")
print(f"  Full r = {sub_s['log_rate'].corr(sub_s['Slope (m/km)']):.4f}")
print(f"  LOO min = {loo_slope.min():.4f}")
print(f"  LOO max = {loo_slope.max():.4f}")
print(f"  LOO mean = {loo_slope.mean():.4f}")
print(f"  LOO std = {loo_slope.std():.4f}")
print(f"  All > 0.3: {np.all(loo_slope > 0.3)}")
print(f"  All > 0.4: {np.all(loo_slope > 0.4)}")

sub_s_with_ref = sub_s.copy()
sub_s_with_ref["loo_r"] = loo_slope
full_r_s = sub_s["log_rate"].corr(sub_s["Slope (m/km)"])
sub_s_with_ref["delta"] = full_r_s - loo_slope
top_influential_s = sub_s_with_ref.iloc[np.argsort(np.abs(sub_s_with_ref["delta"]))[-5:]]
print(f"\n  Most influential references (slope):")
for _, row in top_influential_s.iterrows():
    print(f"    {row['Reference']}: delta={row['delta']:.4f}, loo_r={row['loo_r']:.4f}")

# ── Spearman correlations (robust to outliers) ──
print(f"\n--- Spearman correlations ---")
print(f"Precip Spearman ρ = {sub_p['log_rate'].corr(sub_p['Precipitation (mm/yr)'], method='spearman'):.4f}")
print(f"Slope Spearman ρ = {sub_s['log_rate'].corr(sub_s['Slope (m/km)'], method='spearman'):.4f}")

# ── Winsorization sensitivity ──
print(f"\n--- Winsorization sensitivity ---")
# Try different winsorization levels
for clip_sd in [3, 4, 5, 6, None]:
    df_temp = df2.copy()
    if clip_sd is not None:
        mlr = df_temp["log_rate"].mean()
        slr = df_temp["log_rate"].std()
        df_temp["log_rate"] = df_temp["log_rate"].clip(mlr - clip_sd * slr, mlr + clip_sd * slr)
    ref_temp = ref_agg_cov(df_temp)
    sp = ref_temp.dropna(subset=["Precipitation (mm/yr)"])
    ss = ref_temp.dropna(subset=["Slope (m/km)"])
    rp = sp["log_rate"].corr(sp["Precipitation (mm/yr)"])
    rs = ss["log_rate"].corr(ss["Slope (m/km)"])
    print(f"  clip={clip_sd}: precip r={rp:.4f}, slope r={rs:.4f}")

# ── Positive control: add an extreme outlier ──
print(f"\n--- Positive control: add extreme outlier ---")
np.random.seed(42)
sub_p_test = sub_p.copy()
# Add a reference with extreme values
outlier = pd.DataFrame([{"Reference": "OUTLIER", "log_rate": 5.0, 
                         "Precipitation (mm/yr)": 10000, "Slope (m/km)": 1000,
                         "log_time": 3.0, "process": "glacial"}])
sub_p_with_outlier = pd.concat([sub_p_test, outlier], ignore_index=True)
r_with_outlier = sub_p_with_outlier["log_rate"].corr(sub_p_with_outlier["Precipitation (mm/yr)"])
print(f"With extreme outlier: r={r_with_outlier:.4f}")
# LOO should detect it
loo_test = []
for i in range(len(sub_p_with_outlier)):
    loo = sub_p_with_outlier.drop(i)
    r = loo["log_rate"].corr(loo["Precipitation (mm/yr)"])
    loo_test.append(r)
loo_test = np.array(loo_test)
print(f"LOO min = {loo_test.min():.4f}, max = {loo_test.max():.4f}")
print(f"LOO without outlier = {loo_test[-1]:.4f} (should be close to original)")

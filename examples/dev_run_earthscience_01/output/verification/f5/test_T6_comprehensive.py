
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

# ── Check the slope data files ──
print("=== Slope data files ===")
slope_g = pd.read_csv(os.path.join(workspace, "data/raw/slope_glacial.tsv"), sep="\t")
slope_ng = pd.read_csv(os.path.join(workspace, "data/raw/slope_nonglacial.tsv"), sep="\t")
print(f"Glacial slope file: {slope_g.shape}, columns={list(slope_g.columns)[:5]}")
print(f"Nonglacial slope file: {slope_ng.shape}, columns={list(slope_ng.columns)[:5]}")

# The column names look like they ARE the slope values - let me check
print(f"\nGlacial slope file first column name: '{slope_g.columns[0]}'")
print(f"Nonglacial slope file first column name: '{slope_ng.columns[0]}'")

# These look like they might be slope values used as column headers (parsing issue?)
# Let me check the raw file
with open(os.path.join(workspace, "data/raw/slope_glacial.tsv"), "r") as f:
    first_line = f.readline()
print(f"\nRaw first line of slope_glacial.tsv: {first_line[:200]}")

with open(os.path.join(workspace, "data/raw/slope_nonglacial.tsv"), "r") as f:
    first_line = f.readline()
print(f"Raw first line of slope_nonglacial.tsv: {first_line[:200]}")

# ── Now let's check the actual relationship more carefully ──
# The key question: is the precipitation/slope signal real or an artifact?

# Let's look at the data by compilation to see if the pattern is consistent
print("\n=== Correlations by compilation ===")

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

# Correlations by compilation (with enough data)
for comp in all_ref_cov["compilation"].value_counts().index:
    sub = all_ref_cov[all_ref_cov["compilation"] == comp]
    sp = sub.dropna(subset=["Precipitation (mm/yr)"])
    ss = sub.dropna(subset=["Slope (m/km)"])
    if len(sp) >= 10:
        rp = sp["log_rate"].corr(sp["Precipitation (mm/yr)"])
        rs = ss["log_rate"].corr(ss["Slope (m/km)"])
        print(f"{comp} (n={len(sub)}): precip r={rp:.3f}, slope r={rs:.3f}")

# ── Check: is the relationship linear? ──
print("\n=== Checking linearity ===")
sub_p = all_ref_cov.dropna(subset=["Precipitation (mm/yr)"])
sub_s = all_ref_cov.dropna(subset=["Slope (m/km)"])

# Log-transform the covariates too
sub_p["log_precip"] = np.log10(sub_p["Precipitation (mm/yr)"])
sub_s["log_slope"] = np.log10(sub_s["Slope (m/km)"].clip(lower=1))  # avoid log(0)

r_precip_linear = sub_p["log_rate"].corr(sub_p["Precipitation (mm/yr)"])
r_precip_loglog = sub_p["log_rate"].corr(sub_p["log_precip"])
r_slope_linear = sub_s["log_rate"].corr(sub_s["Slope (m/km)"])
r_slope_loglog = sub_s["log_rate"].corr(sub_s["log_slope"])

print(f"Precip: linear r={r_precip_linear:.4f}, log-log r={r_precip_loglog:.4f}")
print(f"Slope: linear r={r_slope_linear:.4f}, log-log r={r_slope_loglog:.4f}")

# ── Multiple regression: how much variance do precip + slope explain? ──
print("\n=== Multiple regression ===")
sub_both = all_ref_cov.dropna(subset=["Precipitation (mm/yr)", "Slope (m/km)"])
X = sub_both[["Precipitation (mm/yr)", "Slope (m/km)"]].values
y = sub_both["log_rate"].values
reg = LinearRegression().fit(X, y)
r2 = reg.score(X, y)
print(f"R² from precip + slope = {r2:.4f}")
print(f"Coefficients: precip={reg.coef_[0]:.6f}, slope={reg.coef_[1]:.6f}")

# Compare to timescale alone
X_time = sub_both[["log_time"]].values
reg_time = LinearRegression().fit(X_time, y)
r2_time = reg_time.score(X_time, y)
print(f"R² from log_time alone = {r2_time:.4f}")

# Combined
X_all = sub_both[["Precipitation (mm/yr)", "Slope (m/km)", "log_time"]].values
reg_all = LinearRegression().fit(X_all, y)
r2_all = reg_all.score(X_all, y)
print(f"R² from precip + slope + log_time = {r2_all:.4f}")

# ── Check the "sum of r = 1.05" claim more carefully ──
print("\n=== The 'sum of r' metric ===")
print("The finding states: 'The combined signal (sum of r = 1.05) substantially")
print("exceeds the timescale signal (r = -0.24) in explanatory power.'")
print()
print("This is misleading because:")
print("1. Pearson r values are NOT additive")
print("2. The sum of two r values has no statistical meaning")
print("3. A proper comparison would use R² or model comparison")
print()
print(f"R² from precip + slope = {r2:.4f}")
print(f"R² from log_time alone = {r2_time:.4f}")
print(f"So precip+slope explains {r2*100:.1f}% of variance vs {r2_time*100:.1f}% for timescale")
print(f"That's a ratio of {r2/r2_time:.1f}x, not the implied {1.05/0.24:.1f}x")

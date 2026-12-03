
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
         "Precipitation (mm/yr)", "Slope (m/km)", "process", "Methodology"]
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
             "methodology": list(grp["Methodology"].mode())[0]}
        for col in ["Precipitation (mm/yr)", "Slope (m/km)"]:
            vals = grp[col].dropna()
            d[col] = float(vals.median()) if len(vals) > 0 else np.nan
        rows.append(d)
    return pd.DataFrame(rows)

all_ref_cov = ref_agg_cov(df2)

print("=== T4: Methodology confounding ===")
print()

# Check methodology distribution
print("Methodology distribution:")
print(all_ref_cov["methodology"].value_counts())
print()

# Correlations by methodology
for method in all_ref_cov["methodology"].unique():
    sub = all_ref_cov[all_ref_cov["methodology"] == method]
    sp = sub.dropna(subset=["Precipitation (mm/yr)"])
    ss = sub.dropna(subset=["Slope (m/km)"])
    if len(sp) >= 5:
        rp = sp["log_rate"].corr(sp["Precipitation (mm/yr)"])
        print(f"{method} (n={len(sub)}): precip r={rp:.4f} (n_precip={len(sp)})", end="")
    if len(ss) >= 5:
        rs = ss["log_rate"].corr(ss["Slope (m/km)"])
        print(f", slope r={rs:.4f} (n_slope={len(ss)})")
    else:
        print()

# Partial correlation controlling for methodology (one-hot encoded)
print("\n--- Partial correlation controlling for methodology ---")
sub_both = all_ref_cov.dropna(subset=["Precipitation (mm/yr)", "Slope (m/km)"])
# One-hot encode methodology
method_dummies = pd.get_dummies(sub_both["methodology"], prefix="method")
# For partial correlation, we need to control for multiple variables
# Use linear regression residuals approach
from sklearn.linear_model import LinearRegression

def partial_corr_multiple(x, y, Z):
    """Partial correlation of x and y controlling for Z matrix"""
    # Regress x on Z, get residuals
    reg_x = LinearRegression().fit(Z, x)
    res_x = x - reg_x.predict(Z)
    # Regress y on Z, get residuals
    reg_y = LinearRegression().fit(Z, y)
    res_y = y - reg_y.predict(Z)
    return stats.pearsonr(res_x, res_y)[0]

# For precip
Z = method_dummies.values
x_p = sub_both["log_rate"].values
y_p = sub_both["Precipitation (mm/yr)"].values
r_precip_method = partial_corr_multiple(x_p, y_p, Z)
print(f"Partial r(log_rate, precip | methodology) = {r_precip_method:.4f}")

# For slope
y_s = sub_both["Slope (m/km)"].values
r_slope_method = partial_corr_multiple(x_p, y_s, Z)
print(f"Partial r(log_rate, slope | methodology) = {r_slope_method:.4f}")

# Compare to raw
r_precip_raw = stats.pearsonr(x_p, y_p)[0]
r_slope_raw = stats.pearsonr(x_p, y_s)[0]
print(f"Raw r(precip) = {r_precip_raw:.4f}")
print(f"Raw r(slope) = {r_slope_raw:.4f}")

# ── Check the "sum of r = 1.05" claim ──
print("\n--- The 'sum of r = 1.05' metric ---")
print("This is simply precip_r + slope_r = 0.535 + 0.510 = 1.045")
print("This is NOT a standard statistical measure.")
print("Adding Pearson r values has no clear interpretation.")
print("The claim that this 'substantially exceeds the timescale signal (r = -0.24)'")
print("is misleading because r values are not additive.")

# ── Check if the correlations are driven by a few compilations ──
print("\n--- Compilation-level analysis ---")
# Check if glacial data has a "Compilation" column
print("Glacial columns:", list(glacial.columns))
print("Nonglacial columns:", list(nonglacial.columns))

# Check the Compilation field
print("\nGlacial Compilation distribution:")
print(glacial["Compilation"].value_counts().head(20))
print("\nNonglacial Compilation distribution:")
print(nonglacial["Compilation"].value_counts().head(20))

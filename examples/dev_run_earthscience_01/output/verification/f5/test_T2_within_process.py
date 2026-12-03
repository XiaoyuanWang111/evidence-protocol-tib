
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

print("=== T2: Within-process analysis ===")
print()

# Overall correlations
sub_p_all = all_ref_cov.dropna(subset=["Precipitation (mm/yr)"])
sub_s_all = all_ref_cov.dropna(subset=["Slope (m/km)"])
r_precip_all = sub_p_all["log_rate"].corr(sub_p_all["Precipitation (mm/yr)"])
r_slope_all = sub_s_all["log_rate"].corr(sub_s_all["Slope (m/km)"])
print(f"Overall (n={len(all_ref_cov)}):")
print(f"  Precip r = {r_precip_all:.4f}")
print(f"  Slope r = {r_slope_all:.4f}")

# Within-process
for proc in ["glacial", "fluvial"]:
    sub = all_ref_cov[all_ref_cov["process"] == proc]
    sp = sub.dropna(subset=["Precipitation (mm/yr)"])
    ss = sub.dropna(subset=["Slope (m/km)"])
    rp = sp["log_rate"].corr(sp["Precipitation (mm/yr)"]) if len(sp) >= 5 else float('nan')
    rs = ss["log_rate"].corr(ss["Slope (m/km)"]) if len(ss) >= 5 else float('nan')
    print(f"\n{proc} (n={len(sub)}):")
    print(f"  Precip r = {rp:.4f}  (n_precip={len(sp)})")
    print(f"  Slope r = {rs:.4f}  (n_slope={len(ss)})")

# Partial correlation controlling for process (binary)
print("\n--- Partial correlation controlling for process ---")
sub_both = all_ref_cov.dropna(subset=["Precipitation (mm/yr)", "Slope (m/km)"])
# Create binary process indicator
sub_both["is_glacial"] = (sub_both["process"] == "glacial").astype(float)

def partial_corr(x, y, z):
    r_xy = stats.pearsonr(x, y)[0]
    r_xz = stats.pearsonr(x, z)[0]
    r_yz = stats.pearsonr(y, z)[0]
    denom = np.sqrt((1 - r_xz**2) * (1 - r_yz**2))
    if denom == 0:
        return 0.0
    return (r_xy - r_xz * r_yz) / denom

r_precip_proc = partial_corr(sub_both["log_rate"], sub_both["Precipitation (mm/yr)"], sub_both["is_glacial"])
r_slope_proc = partial_corr(sub_both["log_rate"], sub_both["Slope (m/km)"], sub_both["is_glacial"])
print(f"Partial r(log_rate, precip | process) = {r_precip_proc:.4f}")
print(f"Partial r(log_rate, slope | process) = {r_slope_proc:.4f}")

# Also check: are glacial sites systematically wetter/steeper?
print("\n--- Covariate differences by process ---")
for col in ["Precipitation (mm/yr)", "Slope (m/km)"]:
    g = all_ref_cov[all_ref_cov["process"] == "glacial"][col].dropna()
    f = all_ref_cov[all_ref_cov["process"] == "fluvial"][col].dropna()
    print(f"{col}: glacial median={g.median():.1f}, fluvial median={f.median():.1f}")
    t_stat, p_val = stats.mannwhitneyu(g, f, alternative="two-sided")
    print(f"  Mann-Whitney U test: p={p_val:.6f}")

# ── Positive control: create a dataset where process drives the correlation ──
print("\n--- Positive control ---")
np.random.seed(42)
n_g = 50
n_f = 50
# Glacial: high rate, high precip; Fluvial: low rate, low precip
rate_g = np.random.randn(n_g) + 1.0
precip_g = rate_g * 0.8 + np.random.randn(n_g) * 0.6 + 5
rate_f = np.random.randn(n_f) - 1.0
precip_f = rate_f * 0.8 + np.random.randn(n_f) * 0.6 - 5
rates = np.concatenate([rate_g, rate_f])
precips = np.concatenate([precip_g, precip_f])
proc = np.array([1]*n_g + [0]*n_f)
r_overall = stats.pearsonr(rates, precips)[0]
r_within_g = stats.pearsonr(rate_g, precip_g)[0]
r_within_f = stats.pearsonr(rate_f, precip_f)[0]
r_partial = partial_corr(rates, precips, proc)
print(f"Simulated: overall r={r_overall:.4f}, within-glacial r={r_within_g:.4f}, within-fluvial r={r_within_f:.4f}")
print(f"Partial r controlling process = {r_partial:.4f}")
print("This shows the method can detect when process drives the correlation.")

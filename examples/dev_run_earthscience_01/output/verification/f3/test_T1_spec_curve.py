
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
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
g = all_ref[all_ref["process"] == "glacial"]
f = all_ref[all_ref["process"] == "fluvial"]

print("=" * 70)
print("T1: SPECIFICATION CURVE — Method Dependence Test")
print("=" * 70)

# 1. Pearson (original)
rg_p = pearsonr(g["log_rate"], g["log_time"])[0]
rf_p = pearsonr(f["log_rate"], f["log_time"])[0]
diff_p = rg_p - rf_p
print(f"\n1. Pearson r: glacial={rg_p:.4f}, fluvial={rf_p:.4f}, diff={diff_p:.4f}")

# 2. Spearman
rg_s = spearmanr(g["log_rate"], g["log_time"])[0]
rf_s = spearmanr(f["log_rate"], f["log_time"])[0]
diff_s = rg_s - rf_s
print(f"2. Spearman ρ: glacial={rg_s:.4f}, fluvial={rf_s:.4f}, diff={diff_s:.4f}")

# 3. Kendall tau
from scipy.stats import kendalltau
rg_k = kendalltau(g["log_rate"], g["log_time"])[0]
rf_k = kendalltau(f["log_rate"], f["log_time"])[0]
diff_k = rg_k - rf_k
print(f"3. Kendall τ: glacial={rg_k:.4f}, fluvial={rf_k:.4f}, diff={diff_k:.4f}")

# 4. Pearson on log-log (same as 1, just checking)

# 5. Robust correlation (using winsorized data - already winsorized)
# Use trimmed means correlation
from scipy import stats

def trimmed_corr(x, y, trim=0.1):
    """Compute Pearson correlation on trimmed data."""
    # Remove the most extreme trim fraction from each tail
    n = len(x)
    k = int(n * trim)
    if k == 0:
        return pearsonr(x, y)[0]
    # Sort by x, trim extremes
    idx = np.argsort(x)
    x_sorted = x[idx]
    y_sorted = y[idx]
    x_trim = x_sorted[k:-k]
    y_trim = y_sorted[k:-k]
    return pearsonr(x_trim, y_trim)[0]

rg_t = trimmed_corr(g["log_rate"].values, g["log_time"].values, trim=0.05)
rf_t = trimmed_corr(f["log_rate"].values, f["log_time"].values, trim=0.05)
diff_t = rg_t - rf_t
print(f"4. Pearson r (5% trimmed): glacial={rg_t:.4f}, fluvial={rf_t:.4f}, diff={diff_t:.4f}")

# 6. Pearson on row-level data (not aggregated to reference)
# This tests whether the aggregation matters
df_pos = df[df["Erosion rate (mm/yr)"] > 0]
df_pos = df_pos[df_pos["Time interval (yr)"] > 0]
rg_row = pearsonr(df_pos[df_pos["process"]=="glacial"]["log_rate"], 
                   df_pos[df_pos["process"]=="glacial"]["log_time"])[0]
rf_row = pearsonr(df_pos[df_pos["process"]=="fluvial"]["log_rate"], 
                   df_pos[df_pos["process"]=="fluvial"]["log_time"])[0]
diff_row = rg_row - rf_row
print(f"5. Pearson r (row-level, no aggregation): glacial={rg_row:.4f}, fluvial={rf_row:.4f}, diff={diff_row:.4f}")

# 7. Remove Volumetric from both groups (the dominant method in glacial)
g_no_vol = g[g["methodology"] != "Volumetric"]
f_no_vol = f[f["methodology"] != "Volumetric"]
if len(g_no_vol) >= 3 and len(f_no_vol) >= 3:
    rg_nv = pearsonr(g_no_vol["log_rate"], g_no_vol["log_time"])[0]
    rf_nv = pearsonr(f_no_vol["log_rate"], f_no_vol["log_time"])[0]
    diff_nv = rg_nv - rf_nv
    print(f"6. Pearson r (no Volumetric): glacial={rg_nv:.4f} (n={len(g_no_vol)}), fluvial={rf_nv:.4f} (n={len(f_no_vol)}), diff={diff_nv:.4f}")

# 8. Only Volumetric
g_vol = g[g["methodology"] == "Volumetric"]
f_vol = f[f["methodology"] == "Volumetric"]
if len(g_vol) >= 3 and len(f_vol) >= 3:
    rg_v = pearsonr(g_vol["log_rate"], g_vol["log_time"])[0]
    rf_v = pearsonr(f_vol["log_rate"], f_vol["log_time"])[0]
    diff_v = rg_v - rf_v
    print(f"7. Pearson r (only Volumetric): glacial={rg_v:.4f} (n={len(g_vol)}), fluvial={rf_v:.4f} (n={len(f_vol)}), diff={diff_v:.4f}")

# 9. Only Cosmogenic surface
g_cos = g[g["methodology"] == "Cosmogenic surface"]
f_cos = f[f["methodology"] == "Cosmogenic surface"]
if len(g_cos) >= 3 and len(f_cos) >= 3:
    rg_c = pearsonr(g_cos["log_rate"], g_cos["log_time"])[0]
    rf_c = pearsonr(f_cos["log_rate"], f_cos["log_time"])[0]
    diff_c = rg_c - rf_c
    print(f"8. Pearson r (only Cosmogenic surface): glacial={rg_c:.4f} (n={len(g_cos)}), fluvial={rf_c:.4f} (n={len(f_cos)}), diff={diff_c:.4f}")

# 10. Only Cosmogenic detrital
g_cod = g[g["methodology"] == "Cosmogenic detrital"]
f_cod = f[f["methodology"] == "Cosmogenic detrital"]
if len(g_cod) >= 3 and len(f_cod) >= 3:
    rg_cd = pearsonr(g_cod["log_rate"], g_cod["log_time"])[0]
    rf_cd = pearsonr(f_cod["log_rate"], f_cod["log_time"])[0]
    diff_cd = rg_cd - rf_cd
    print(f"9. Pearson r (only Cosmogenic detrital): glacial={rg_cd:.4f} (n={len(g_cod)}), fluvial={rf_cd:.4f} (n={len(f_cod)}), diff={diff_cd:.4f}")

# 11. Only Thermochronometric (glacial only, no fluvial)
g_th = g[g["methodology"] == "Thermochronometric"]
f_th = f[f["methodology"] == "Thermochronometric"]
if len(g_th) >= 3 and len(f_th) >= 3:
    rg_th = pearsonr(g_th["log_rate"], g_th["log_time"])[0]
    rf_th = pearsonr(f_th["log_rate"], f_th["log_time"])[0]
    diff_th = rg_th - rf_th
    print(f"10. Pearson r (only Thermochronometric): glacial={rg_th:.4f} (n={len(g_th)}), fluvial={rf_th:.4f} (n={len(f_th)}), diff={diff_th:.4f}")
else:
    print(f"10. Thermochronometric: glacial n={len(g_th)}, fluvial n={len(f_th)} — can't compare")

print("\n" + "=" * 70)
print("SUMMARY: Sign of difference across specifications")
print("=" * 70)
print(f"Pearson: {diff_p:+.4f} ({'negative' if diff_p < 0 else 'positive'})")
print(f"Spearman: {diff_s:+.4f} ({'negative' if diff_s < 0 else 'positive'})")
print(f"Kendall: {diff_k:+.4f} ({'negative' if diff_k < 0 else 'positive'})")
print(f"Trimmed (5%): {diff_t:+.4f} ({'negative' if diff_t < 0 else 'positive'})")
print(f"Row-level: {diff_row:+.4f} ({'negative' if diff_row < 0 else 'positive'})")
if len(g_no_vol) >= 3 and len(f_no_vol) >= 3:
    print(f"No Volumetric: {diff_nv:+.4f} ({'negative' if diff_nv < 0 else 'positive'})")
if len(g_vol) >= 3 and len(f_vol) >= 3:
    print(f"Only Volumetric: {diff_v:+.4f} ({'negative' if diff_v < 0 else 'positive'})")
if len(g_cos) >= 3 and len(f_cos) >= 3:
    print(f"Only Cosmogenic surface: {diff_c:+.4f} ({'negative' if diff_c < 0 else 'positive'})")
if len(g_cod) >= 3 and len(f_cod) >= 3:
    print(f"Only Cosmogenic detrital: {diff_cd:+.4f} ({'negative' if diff_cd < 0 else 'positive'})")

# output/revision_analyses.py -- Additional analyses for revised report.
# Writes methodology-stratified correlations, specification curves, compilation-by-compilation correlations.
import json
import os
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, kendalltau

glacial = pd.read_csv("data/raw/glacial_erosion_Earth.tsv", sep="\t")
nonglacial = pd.read_csv("data/raw/nonglacial_erosion_Earth.tsv", sep="\t")
glacial["process"] = "glacial"
nonglacial["process"] = "fluvial"

keep = ["Reference", "Methodology", "Compilation", "Erosion rate (mm/yr)", "Time interval (yr)",
        "Area (km2)", "Precipitation (mm/yr)", "Slope (m/km)", "process"]
all_cols = [c for c in keep if c in glacial.columns or c in nonglacial.columns]
df = pd.concat([glacial[[c for c in all_cols if c in glacial.columns]],
                nonglacial[[c for c in all_cols if c in nonglacial.columns]]], ignore_index=True, join="outer")
df = df[df["Erosion rate (mm/yr)"] > 0]
df = df[df["Time interval (yr)"] > 0]
df["log_rate"] = np.log10(df["Erosion rate (mm/yr)"])

def ref_agg(subset):
    rows = []
    for ref, grp in subset.groupby("Reference"):
        d = {"Reference": ref, "log_rate": float(grp["log_rate"].median()),
             "process": list(grp["process"].mode())[0],
             "methodology": list(grp["Methodology"].mode())[0],
             "log_time": float(np.log10(grp["Time interval (yr)"].median())),
             "log_area": float(np.log10(grp["Area (km2)"].median())) if "Area (km2)" in grp.columns else np.nan}
        for col in ["Precipitation (mm/yr)", "Slope (m/km)"]:
            vals = grp[col].dropna()
            d[col] = float(vals.median()) if len(vals) > 0 else np.nan
        comps = grp["Compilation"].value_counts()
        d["Compilation"] = comps.index[0] if len(comps) > 0 else "unknown"
        rows.append(d)
    return pd.DataFrame(rows)

all_ref = ref_agg(df)
all_ref = all_ref.dropna(subset=["log_time"]).reset_index(drop=True)

rng = np.random.default_rng(42)
n_perm = 10000
results = {}

# F1: Methodology-stratified rate-timescale correlations
print("=== F1: Methodology-stratified rate-timescale correlations ===")
f1_meth = {}
for meth in sorted(all_ref["methodology"].unique()):
    sub = all_ref[all_ref["methodology"] == meth]
    r = pearsonr(sub["log_rate"], sub["log_time"])[0] if len(sub) >= 3 else np.nan
    f1_meth[meth] = {"r": r, "n": len(sub)}
    print(f"  {meth}: r = {r:.3f}, n = {len(sub)}")

no_cosmo = all_ref[~all_ref["methodology"].str.contains("Cosmogenic", case=False, na=False)]
r_noc = pearsonr(no_cosmo["log_rate"], no_cosmo["log_time"])[0]
f1_meth["Excluding Cosmogenic"] = {"r": r_noc, "n": len(no_cosmo)}
print(f"  Excluding Cosmogenic: r = {r_noc:.3f}, n = {len(no_cosmo)}")

no_cd = all_ref[all_ref["methodology"] != "Cosmogenic detrital"]
r_nocd = pearsonr(no_cd["log_rate"], no_cd["log_time"])[0]
f1_meth["Excluding Cosmogenic detrital"] = {"r": r_nocd, "n": len(no_cd)}
print(f"  Excluding Cosmogenic detrital: r = {r_nocd:.3f}, n = {len(no_cd)}")

obs_r = pearsonr(all_ref["log_rate"], all_ref["log_time"])[0]
null_r = np.empty(n_perm)
for i in range(n_perm):
    shuffled = all_ref.copy()
    for meth in shuffled["methodology"].unique():
        mask = shuffled["methodology"] == meth
        shuffled.loc[mask, "log_time"] = rng.permutation(shuffled.loc[mask, "log_time"].values)
    null_r[i] = pearsonr(shuffled["log_rate"], shuffled["log_time"])[0]
p_strat = (1 + np.sum(null_r <= obs_r)) / (n_perm + 1)
f1_strat = {"observed_r": obs_r if not np.isnan(obs_r) else None,
            "null_mean": float(np.mean(null_r)), "null_sd": float(np.std(null_r)),
            "p_value": p_strat, "n_permutations": n_perm}
print(f"  Overall r = {obs_r:.3f}, stratified permutation p = {p_strat:.6f}")
results["F1_methodology_stratified"] = f1_meth
results["F1_stratified_permutation"] = f1_strat

# Partial correlation controlling for methodology
import statsmodels.api as sm
y = all_ref["log_rate"].values
X = pd.get_dummies(all_ref["methodology"], drop_first=True)
X["log_time"] = all_ref["log_time"].values
X = sm.add_constant(X).astype(float)
X = X.dropna()
y_aligned = y[X.index]
model = sm.OLS(y_aligned, X).fit()
results["F1_partial_controlling_methodology"] = {
    "coef": float(model.params.get("log_time", np.nan)),
    "p": float(model.pvalues.get("log_time", np.nan))}
print(f"  Partial r controlling methodology: coef = {model.params.get('log_time', np.nan):.3f}, "
      f"p = {model.pvalues.get('log_time', np.nan):.6f}")

# F3: Specification curve
print("\n=== F3: Specification curve ===")
g_idx = all_ref["process"] == "glacial"
f_idx = all_ref["process"] == "fluvial"
f3_spec = {}

rp_g = pearsonr(all_ref.loc[g_idx, "log_rate"], all_ref.loc[g_idx, "log_time"])[0]
rp_f = pearsonr(all_ref.loc[f_idx, "log_rate"], all_ref.loc[f_idx, "log_time"])[0]
f3_spec["Pearson_r"] = {"glacial": rp_g, "fluvial": rp_f, "diff": rp_g - rp_f}

rs_g = spearmanr(all_ref.loc[g_idx, "log_rate"], all_ref.loc[g_idx, "log_time"])[0]
rs_f = spearmanr(all_ref.loc[f_idx, "log_rate"], all_ref.loc[f_idx, "log_time"])[0]
f3_spec["Spearman_rho"] = {"glacial": rs_g, "fluvial": rs_f, "diff": rs_g - rs_f}

tk_g = kendalltau(all_ref.loc[g_idx, "log_rate"], all_ref.loc[g_idx, "log_time"])[0]
tk_f = kendalltau(all_ref.loc[f_idx, "log_rate"], all_ref.loc[f_idx, "log_time"])[0]
f3_spec["Kendall_tau"] = {"glacial": tk_g, "fluvial": tk_f, "diff": tk_g - tk_f}

for meth in ["Volumetric", "Cosmogenic detrital", "Cosmogenic surface"]:
    sub = all_ref[all_ref["methodology"] == meth]
    g_sub = sub[sub["process"] == "glacial"]
    f_sub = sub[sub["process"] == "fluvial"]
    if len(g_sub) >= 3 and len(f_sub) >= 3:
        r_g = pearsonr(g_sub["log_rate"], g_sub["log_time"])[0]
        r_f = pearsonr(f_sub["log_rate"], f_sub["log_time"])[0]
        f3_spec[f"Within_{meth}_Pearson"] = {"glacial_r": r_g, "fluvial_r": r_f, "diff": r_g - r_f}
        print(f"  {meth}: glacial r = {r_g:.3f}, fluvial r = {r_f:.3f}, diff = {r_g - r_f:.3f}")

no_vol = all_ref[all_ref["methodology"] != "Volumetric"]
g_nv = no_vol[no_vol["process"] == "glacial"]
f_nv = no_vol[no_vol["process"] == "fluvial"]
if len(g_nv) >= 3 and len(f_nv) >= 3:
    r_g_nv = pearsonr(g_nv["log_rate"], g_nv["log_time"])[0]
    r_f_nv = pearsonr(f_nv["log_rate"], f_nv["log_time"])[0]
    f3_spec["Excluding_Volumetric_Pearson"] = {"glacial_r": r_g_nv, "fluvial_r": r_f_nv, "diff": r_g_nv - r_f_nv}
    print(f"  Excluding Volumetric: glacial r = {r_g_nv:.3f}, fluvial r = {r_f_nv:.3f}, diff = {r_g_nv - r_f_nv:.3f}")

results["F3_specification_curve"] = f3_spec

# F4: Volumetric area-rate
print("\n=== F4: Volumetric area-rate ===")
vol = all_ref[all_ref["methodology"] == "Volumetric"].dropna(subset=["log_area"])
r_vol_area = pearsonr(vol["log_rate"], vol["log_area"])[0]
null_area = np.empty(n_perm)
for i in range(n_perm):
    null_area[i] = pearsonr(vol["log_rate"], rng.permutation(vol["log_area"].values))[0]
p_area = (1 + np.sum(np.abs(null_area) >= np.abs(r_vol_area))) / (n_perm + 1)
results["F4_volumetric_area_rate"] = {"r": r_vol_area, "n": len(vol),
    "null_mean": float(np.mean(null_area)), "null_sd": float(np.std(null_area)), "p_value": p_area}
print(f"  Volumetric r(log_rate, log_area) = {r_vol_area:.3f}, n = {len(vol)}, p = {p_area:.6f}")

# F5: Compilation-specific slope correlations (fluvial only)
print("\n=== F5: Compilation-specific slope correlations (fluvial) ===")
fluvial = all_ref[all_ref["process"] == "fluvial"].dropna(subset=["Slope (m/km)"])
f5_slope_comp = {}
for comp in sorted(fluvial["Compilation"].unique()):
    sub = fluvial[fluvial["Compilation"] == comp]
    if len(sub) >= 3:
        r = pearsonr(sub["log_rate"], sub["Slope (m/km)"])[0]
        r_s = spearmanr(sub["log_rate"], sub["Slope (m/km)"])[0]
        f5_slope_comp[comp] = {"pearson_r": r, "spearman_rho": r_s, "n": len(sub)}
        print(f"  {comp}: Pearson r = {r:.3f}, Spearman = {r_s:.3f}, n = {len(sub)}")

no_oct = fluvial[fluvial["Compilation"] != "OCTOPUS"]
r_no_oct = pearsonr(no_oct["log_rate"], no_oct["Slope (m/km)"])[0]
f5_slope_comp["Fluvial_excl_OCTOPUS"] = {"pearson_r": r_no_oct, "n": len(no_oct)}
print(f"  Fluvial excl OCTOPUS: Pearson r = {r_no_oct:.3f}, n = {len(no_oct)}")

results["F5_slope_by_compilation"] = f5_slope_comp

os.makedirs("output/evidence", exist_ok=True)
with open("output/evidence/revision_analyses.json", "w") as fh:
    json.dump(results, fh, indent=2, default=str)

print(f"\nResults written to output/evidence/revision_analyses.json")

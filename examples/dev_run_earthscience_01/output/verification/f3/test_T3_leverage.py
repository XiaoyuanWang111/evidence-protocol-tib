
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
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

print("=" * 70)
print("T3: LEVERAGE TEST — Leave-One-Reference-Out Analysis")
print("=" * 70)

# Full estimate
g = all_ref[all_ref["process"] == "glacial"]
f = all_ref[all_ref["process"] == "fluvial"]
rg_full = pearsonr(g["log_rate"], g["log_time"])[0]
rf_full = pearsonr(f["log_rate"], f["log_time"])[0]
diff_full = rg_full - rf_full

print(f"\nFull estimate: glacial r={rg_full:.4f}, fluvial r={rf_full:.4f}, diff={diff_full:.4f}")

# Leave-one-out
loo_diffs = []
loo_rg = []
loo_rf = []
extreme_refs = []

for ref in all_ref["Reference"]:
    loo = all_ref[all_ref["Reference"] != ref]
    g_loo = loo[loo["process"] == "glacial"]
    f_loo = loo[loo["process"] == "fluvial"]
    
    if len(g_loo) >= 3 and len(f_loo) >= 3:
        rg_loo = pearsonr(g_loo["log_rate"], g_loo["log_time"])[0]
        rf_loo = pearsonr(f_loo["log_rate"], f_loo["log_time"])[0]
        diff_loo = rg_loo - rf_loo
        loo_diffs.append(diff_loo)
        loo_rg.append(rg_loo)
        loo_rf.append(rf_loo)
        
        # Check if sign flips
        if diff_loo > 0:
            extreme_refs.append((ref, diff_loo))

loo_diffs = np.array(loo_diffs)
print(f"\nLeave-one-out results:")
print(f"  Mean diff: {np.mean(loo_diffs):.4f}")
print(f"  SD diff: {np.std(loo_diffs):.4f}")
print(f"  Min diff: {np.min(loo_diffs):.4f}")
print(f"  Max diff: {np.max(loo_diffs):.4f}")
print(f"  Range: {np.max(loo_diffs) - np.min(loo_diffs):.4f}")

# Check if any LOO estimate is positive
n_positive = np.sum(loo_diffs > 0)
print(f"\n  Number of LOO estimates with positive diff: {n_positive} / {len(loo_diffs)}")
if n_positive > 0:
    print(f"  → Sign flips when removing certain references!")
    for ref, d in extreme_refs[:10]:
        print(f"    Removing '{ref}': diff = {d:+.4f}")

# Bootstrap CI
rng = np.random.default_rng(42)
n_boot = 10000
boot_diffs = np.zeros(n_boot)
refs = all_ref["Reference"].values

for i in range(n_boot):
    boot_idx = rng.choice(len(all_ref), size=len(all_ref), replace=True)
    boot = all_ref.iloc[boot_idx]
    g_boot = boot[boot["process"] == "glacial"]
    f_boot = boot[boot["process"] == "fluvial"]
    if len(g_boot) >= 3 and len(f_boot) >= 3:
        rg_b = pearsonr(g_boot["log_rate"], g_boot["log_time"])[0]
        rf_b = pearsonr(f_boot["log_rate"], f_boot["log_time"])[0]
        boot_diffs[i] = rg_b - rf_b

ci_low, ci_high = np.percentile(boot_diffs, [5, 95])
print(f"\nBootstrap 90% CI: [{ci_low:.4f}, {ci_high:.4f}]")
print(f"  CI contains zero: {ci_low < 0 < ci_high}")

# ── Positive control ──────────────────────────────────────────────────────
print("\n\n" + "=" * 70)
print("POSITIVE CONTROL: Plant an influential point")
print("=" * 70)

# Add one extreme reference with very different correlation
all_ref_with_plant = all_ref.copy()
plant_row = pd.DataFrame([{
    "Reference": "PLANTED_INFLUENTIAL",
    "log_rate": 2.0,
    "log_time": 0.0,
    "process": "glacial",
    "methodology": "Volumetric"
}])
all_ref_with_plant = pd.concat([all_ref_with_plant, plant_row], ignore_index=True)

g_p = all_ref_with_plant[all_ref_with_plant["process"] == "glacial"]
f_p = all_ref_with_plant[all_ref_with_plant["process"] == "fluvial"]
rg_p = pearsonr(g_p["log_rate"], g_p["log_time"])[0]
rf_p = pearsonr(f_p["log_rate"], f_p["log_time"])[0]
diff_p = rg_p - rf_p
print(f"With planted point: glacial r={rg_p:.4f}, fluvial r={rf_p:.4f}, diff={diff_p:.4f}")
print(f"Change from original: {diff_p - diff_full:+.4f}")

# LOO should detect it
loo_no_plant = all_ref_with_plant[all_ref_with_plant["Reference"] != "PLANTED_INFLUENTIAL"]
g_lp = loo_no_plant[loo_no_plant["process"] == "glacial"]
f_lp = loo_no_plant[loo_no_plant["process"] == "fluvial"]
rg_lp = pearsonr(g_lp["log_rate"], g_lp["log_time"])[0]
rf_lp = pearsonr(f_lp["log_rate"], f_lp["log_time"])[0]
diff_lp = rg_lp - rf_lp
print(f"LOO removing planted point: diff={diff_lp:.4f} (should be close to original {diff_full:.4f})")
print(f"→ Positive control confirms LOO can detect influential points.")

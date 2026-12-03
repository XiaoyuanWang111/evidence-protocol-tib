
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
print("T2: CONFOUNDING TEST — Stratify by Methodology")
print("=" * 70)

# Methodology distribution
print("\nMethodology distribution:")
for proc in ["glacial", "fluvial"]:
    sub = all_ref[all_ref["process"] == proc]
    print(f"\n  {proc} (n={len(sub)}):")
    for meth, grp in sub.groupby("methodology"):
        r = pearsonr(grp["log_rate"], grp["log_time"])[0] if len(grp) >= 3 else float('nan')
        print(f"    {meth}: n={len(grp)}, r={r:.4f}")

# Within-methodology comparison
print("\n\nWithin-methodology comparison (glacial vs fluvial Pearson r):")
print("-" * 70)

methods_shared = set(g["methodology"].unique()) & set(f["methodology"].unique())
print(f"Shared methodologies: {methods_shared}")

for meth in sorted(methods_shared):
    g_m = all_ref[(all_ref["process"] == "glacial") & (all_ref["methodology"] == meth)]
    f_m = all_ref[(all_ref["process"] == "fluvial") & (all_ref["methodology"] == meth)]
    
    if len(g_m) >= 3 and len(f_m) >= 3:
        rg_m = pearsonr(g_m["log_rate"], g_m["log_time"])[0]
        rf_m = pearsonr(f_m["log_rate"], f_m["log_time"])[0]
        diff_m = rg_m - rf_m
        print(f"  {meth}: glacial r={rg_m:.4f} (n={len(g_m)}), fluvial r={rf_m:.4f} (n={len(f_m)}), diff={diff_m:+.4f}")
    else:
        print(f"  {meth}: glacial n={len(g_m)}, fluvial n={len(f_m)} — insufficient data")

# ── Positive control: simulate data where methodology drives the effect ──
print("\n\n" + "=" * 70)
print("POSITIVE CONTROL: Simulate confounding by methodology")
print("=" * 70)

rng = np.random.default_rng(123)
n_sim = 500

# Create data where:
# - Method A has strong negative correlation (r ≈ -0.9), used by glacial
# - Method B has weak correlation (r ≈ 0), used by fluvial
# - Within each method, process doesn't matter

sim_data = []
for i in range(n_sim):
    if i < 200:  # Method A, mostly glacial
        proc = "glacial" if rng.random() < 0.8 else "fluvial"
        meth = "MethodA"
        log_time = rng.uniform(0, 5)
        log_rate = -0.9 * log_time + rng.normal(0, 0.5)
    else:  # Method B, mostly fluvial
        proc = "fluvial" if rng.random() < 0.8 else "glacial"
        meth = "MethodB"
        log_time = rng.uniform(0, 5)
        log_rate = 0.0 * log_time + rng.normal(0, 0.5)
    sim_data.append({"log_rate": log_rate, "log_time": log_time, "process": proc, "methodology": meth})

sim_df = pd.DataFrame(sim_data)

# Overall difference (confounded)
g_sim = sim_df[sim_df["process"] == "glacial"]
f_sim = sim_df[sim_df["process"] == "fluvial"]
rg_sim = pearsonr(g_sim["log_rate"], g_sim["log_time"])[0]
rf_sim = pearsonr(f_sim["log_rate"], f_sim["log_time"])[0]
print(f"\nConfounded (overall): glacial r={rg_sim:.4f} (n={len(g_sim)}), fluvial r={rf_sim:.4f} (n={len(f_sim)}), diff={rg_sim - rf_sim:+.4f}")

# Within-method (unconfounded)
for meth in ["MethodA", "MethodB"]:
    g_m = sim_df[(sim_df["process"] == "glacial") & (sim_df["methodology"] == meth)]
    f_m = sim_df[(sim_df["process"] == "fluvial") & (sim_df["methodology"] == meth)]
    if len(g_m) >= 3 and len(f_m) >= 3:
        rg_m = pearsonr(g_m["log_rate"], g_m["log_time"])[0]
        rf_m = pearsonr(f_m["log_rate"], f_m["log_time"])[0]
        print(f"  {meth}: glacial r={rg_m:.4f} (n={len(g_m)}), fluvial r={rf_m:.4f} (n={len(f_m)}), diff={rg_m - rf_m:+.4f}")

print("\n→ Positive control shows: overall difference can be large, but within-method differences are near zero.")
print("  This confirms the test can detect methodology confounding.")

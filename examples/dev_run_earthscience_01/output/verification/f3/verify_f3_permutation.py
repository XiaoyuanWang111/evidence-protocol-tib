
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
import json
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

# ── Reference-level aggregation ────────────────────────────────────────────
def ref_agg(subset):
    rows = []
    for ref, grp in subset.groupby("Reference"):
        rows.append({
            "Reference": ref,
            "log_rate": float(grp["log_rate"].median()),
            "log_time": float(grp["log_time"].median()),
            "process": list(grp["process"].mode())[0] if len(grp["process"].mode()) > 0 else "unknown",
        })
    return pd.DataFrame(rows)

all_ref = ref_agg(df)
gmask = all_ref["process"].values == "glacial"

# ── Observed ───────────────────────────────────────────────────────────────
rg = pearsonr(all_ref.loc[gmask, "log_rate"], all_ref.loc[gmask, "log_time"])[0]
rf = pearsonr(all_ref.loc[~gmask, "log_rate"], all_ref.loc[~gmask, "log_time"])[0]
obs_diff = rg - rf

print(f"Observed: glacial r={rg:.4f}, fluvial r={rf:.4f}, diff={obs_diff:.4f}")

# ── Permutation test (same as agent: shuffle log_time within each process) ─
rng = np.random.default_rng(42)
n_perm = 10000
null_diffs = np.zeros(n_perm)

y_all = all_ref["log_rate"].values
x_all = all_ref["log_time"].values

for i in range(n_perm):
    # Shuffle log_time within each process group (same as agent's code)
    x_perm = x_all.copy()
    x_perm[gmask] = rng.permutation(x_all[gmask])
    x_perm[~gmask] = rng.permutation(x_all[~gmask])
    
    rg_perm = pearsonr(y_all[gmask], x_perm[gmask])[0]
    rf_perm = pearsonr(y_all[~gmask], x_perm[~gmask])[0]
    null_diffs[i] = rg_perm - rf_perm

p_two_sided = (1 + np.sum(np.abs(null_diffs) >= np.abs(obs_diff))) / (n_perm + 1)

print(f"\nPermutation test (within-process shuffling of log_time):")
print(f"  Null mean: {np.mean(null_diffs):.4f}")
print(f"  Null SD: {np.std(null_diffs):.4f}")
print(f"  Two-sided p: {p_two_sided:.4f}")
print(f"  Agent's p: 0.367 (from null_model_permutation_tests.json)")

# ── Alternative permutation: shuffle process labels ────────────────────────
# This tests a different null: that the two groups are exchangeable
null_diffs2 = np.zeros(n_perm)
all_vals = all_ref[["log_rate", "log_time"]].values
n_g = gmask.sum()

for i in range(n_perm):
    perm_idx = rng.permutation(len(all_ref))
    g_idx = perm_idx[:n_g]
    f_idx = perm_idx[n_g:]
    rg_perm = pearsonr(all_ref["log_rate"].values[g_idx], all_ref["log_time"].values[g_idx])[0]
    rf_perm = pearsonr(all_ref["log_rate"].values[f_idx], all_ref["log_time"].values[f_idx])[0]
    null_diffs2[i] = rg_perm - rf_perm

p2 = (1 + np.sum(np.abs(null_diffs2) >= np.abs(obs_diff))) / (n_perm + 1)
print(f"\nPermutation test (shuffle process labels):")
print(f"  Null mean: {np.mean(null_diffs2):.4f}")
print(f"  Null SD: {np.std(null_diffs2):.4f}")
print(f"  Two-sided p: {p2:.4f}")

# ── Check: what if we shuffle log_time across ALL refs (ignoring process)? ─
null_diffs3 = np.zeros(n_perm)
for i in range(n_perm):
    x_perm = rng.permutation(x_all)
    rg_perm = pearsonr(y_all[gmask], x_perm[gmask])[0]
    rf_perm = pearsonr(y_all[~gmask], x_perm[~gmask])[0]
    null_diffs3[i] = rg_perm - rf_perm

p3 = (1 + np.sum(np.abs(null_diffs3) >= np.abs(obs_diff))) / (n_perm + 1)
print(f"\nPermutation test (shuffle log_time across ALL refs):")
print(f"  Null mean: {np.mean(null_diffs3):.4f}")
print(f"  Null SD: {np.std(null_diffs3):.4f}")
print(f"  Two-sided p: {p3:.4f}")

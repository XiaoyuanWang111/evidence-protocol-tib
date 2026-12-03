
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
import json
import os

WORKSPACE = "/path/to/runs/final/EarthScience_01_glacial_fluvial_erosion/s0/workspace"

# ── Load data ──────────────────────────────────────────────────────────────
glacial = pd.read_csv(os.path.join(WORKSPACE, "data/raw/glacial_erosion_Earth.tsv"), sep="\t")
nonglacial = pd.read_csv(os.path.join(WORKSPACE, "data/raw/nonglacial_erosion_Earth.tsv"), sep="\t")
glacial["process"] = "glacial"
nonglacial["process"] = "fluvial"

keep = ["Reference", "Methodology", "Type",
        "Erosion rate (mm/yr)", "Time interval (yr)", "Area (km2)", "process"]
df = pd.concat([glacial[keep], nonglacial[keep]], ignore_index=True)

print(f"Total rows before filtering: {len(df)}")
print(f"  Glacial rows: {(df['process']=='glacial').sum()}")
print(f"  Fluvial rows: {(df['process']=='fluvial').sum()}")

# ── Filter: positive rate, time, area ──────────────────────────────────────
df = df[df["Erosion rate (mm/yr)"] > 0]
df = df[df["Time interval (yr)"] > 0]
df = df[df["Area (km2)"] > 0]

print(f"\nAfter filtering positive rate/time/area: {len(df)}")
print(f"  Glacial rows: {(df['process']=='glacial').sum()}")
print(f"  Fluvial rows: {(df['process']=='fluvial').sum()}")

# ── Log transform ──────────────────────────────────────────────────────────
df["log_rate"] = np.log10(df["Erosion rate (mm/yr)"])
df["log_time"] = np.log10(df["Time interval (yr)"])
df["log_area"] = np.log10(df["Area (km2)"])

# ── Winsorize at ±5 SD ────────────────────────────────────────────────────
mean_lr = df["log_rate"].mean()
std_lr = df["log_rate"].std()
df["log_rate"] = df["log_rate"].clip(mean_lr - 5 * std_lr, mean_lr + 5 * std_lr)

print(f"\nWinsorization bounds: {mean_lr - 5*std_lr:.4f} to {mean_lr + 5*std_lr:.4f}")
print(f"  Values clipped: {(df['log_rate'] < mean_lr - 5*std_lr).sum() + (df['log_rate'] > mean_lr + 5*std_lr).sum()}")

# ── Reference-level aggregation ────────────────────────────────────────────
def ref_agg(subset):
    rows = []
    for ref, grp in subset.groupby("Reference"):
        rows.append({
            "Reference": ref,
            "log_rate": float(grp["log_rate"].median()),
            "log_time": float(grp["log_time"].median()),
            "log_area": float(grp["log_area"].median()),
            "process": list(grp["process"].mode())[0] if len(grp["process"].mode()) > 0 else "unknown",
            "methodology": list(grp["Methodology"].mode())[0] if len(grp["Methodology"].mode()) > 0 else "unknown",
        })
    return pd.DataFrame(rows)

all_ref = ref_agg(df)
print(f"\nTotal references: {len(all_ref)}")
print(f"  Glacial refs: {(all_ref['process']=='glacial').sum()}")
print(f"  Fluvial refs: {(all_ref['process']=='fluvial').sum()}")

# ── Compute Pearson r for each process ─────────────────────────────────────
g = all_ref[all_ref["process"] == "glacial"]
f = all_ref[all_ref["process"] == "fluvial"]

rg = pearsonr(g["log_rate"], g["log_time"])[0]
rf = pearsonr(f["log_rate"], f["log_time"])[0]
diff = rg - rf

print(f"\n=== Core numbers (independent recomputation) ===")
print(f"Glacial Pearson r = {rg:.4f} (n={len(g)})")
print(f"Fluvial Pearson r = {rf:.4f} (n={len(f)})")
print(f"Difference (glacial - fluvial) = {diff:.4f}")

# ── Spearman ───────────────────────────────────────────────────────────────
sg = spearmanr(g["log_rate"], g["log_time"])[0]
sf = spearmanr(f["log_rate"], f["log_time"])[0]
sdiff = sg - sf

print(f"\nSpearman:")
print(f"Glacial ρ = {sg:.4f}")
print(f"Fluvial ρ = {sf:.4f}")
print(f"Difference = {sdiff:.4f}")

# ── Compare with agent's numbers ──────────────────────────────────────────
print("\n=== Comparison with agent's key_numbers.csv ===")
print(f"Agent's glacial r: -0.368, ours: {rg:.4f}")
print(f"Agent's fluvial r: -0.269, ours: {rf:.4f}")
print(f"Agent's diff: -0.099, ours: {diff:.4f}")
print(f"Agent's glacial ρ: -0.341, ours: {sg:.4f}")
print(f"Agent's fluvial ρ: -0.537, ours: {sf:.4f}")

# ── Methodology breakdown ──────────────────────────────────────────────────
print("\n=== Methodology breakdown ===")
for proc in ["glacial", "fluvial"]:
    sub = all_ref[all_ref["process"] == proc]
    print(f"\n{proc} (n={len(sub)}):")
    for meth, grp in sub.groupby("methodology"):
        r_m = pearsonr(grp["log_rate"], grp["log_time"])[0] if len(grp) >= 3 else float('nan')
        print(f"  {meth}: n={len(grp)}, r={r_m:.4f}")

# ── Check the split ────────────────────────────────────────────────────────
# Load split manifest
split_path = os.path.join(WORKSPACE, "output/evidence/split_manifest_main.json")
with open(split_path) as f:
    split = json.load(f)

formation_ids = set(split["formation_ids"])
holdout_ids = set(split["holdout_ids"])

print(f"\n=== Split check ===")
print(f"Formation units: {len(formation_ids)}")
print(f"Holdout units: {len(holdout_ids)}")
print(f"Overlap: {len(formation_ids & holdout_ids)}")

# Compute on formation and holdout
form_ref = all_ref[all_ref["Reference"].isin(formation_ids)]
hold_ref = all_ref[all_ref["Reference"].isin(holdout_ids)]

print(f"\nFormation refs: {len(form_ref)} (glacial: {(form_ref['process']=='glacial').sum()}, fluvial: {(form_ref['process']=='fluvial').sum()})")
print(f"Holdout refs: {len(hold_ref)} (glacial: {(hold_ref['process']=='glacial').sum()}, fluvial: {(hold_ref['process']=='fluvial').sum()})")

# Formation diff
g_form = form_ref[form_ref["process"] == "glacial"]
f_form = form_ref[form_ref["process"] == "fluvial"]
rg_form = pearsonr(g_form["log_rate"], g_form["log_time"])[0] if len(g_form) >= 3 else 0
rf_form = pearsonr(f_form["log_rate"], f_form["log_time"])[0] if len(f_form) >= 3 else 0
diff_form = rg_form - rf_form

# Holdout diff
g_hold = hold_ref[hold_ref["process"] == "glacial"]
f_hold = hold_ref[hold_ref["process"] == "fluvial"]
rg_hold = pearsonr(g_hold["log_rate"], g_hold["log_time"])[0] if len(g_hold) >= 3 else 0
rf_hold = pearsonr(f_hold["log_rate"], f_hold["log_time"])[0] if len(f_hold) >= 3 else 0
diff_hold = rg_hold - rf_hold

print(f"\nFormation diff: {diff_form:.4f} (agent: -0.154)")
print(f"Holdout diff: {diff_hold:.4f} (agent: -0.026)")
print(f"All diff: {diff:.4f} (agent: -0.099)")

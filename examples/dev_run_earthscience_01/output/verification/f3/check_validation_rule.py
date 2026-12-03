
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

# Load split
with open(os.path.join(WORKSPACE, "output/evidence/split_manifest_main.json")) as f:
    split = json.load(f)

formation_ids = set(split["train_ids"])
holdout_ids = set(split["holdout_ids"])

form_ref = all_ref[all_ref["Reference"].isin(formation_ids)]
hold_ref = all_ref[all_ref["Reference"].isin(holdout_ids)]

print("=" * 70)
print("CHECKING THE VALIDATION RULE")
print("=" * 70)

# The validation rule was: abs(holdout_diff) > 0.0
# The formation diff was -0.154, holdout diff was -0.026
# The rule was "abs> 0.0" which means: if |holdout| > 0, support
# But this is a very weak rule! Any non-zero value passes.

print("Formation diff:", end=" ")
g_f = form_ref[form_ref["process"] == "glacial"]
f_f = form_ref[form_ref["process"] == "fluvial"]
rg_f = pearsonr(g_f["log_rate"], g_f["log_time"])[0] if len(g_f) >= 3 else 0
rf_f = pearsonr(f_f["log_rate"], f_f["log_time"])[0] if len(f_f) >= 3 else 0
print(f"{rg_f - rf_f:.4f}")

print("Holdout diff:", end=" ")
g_h = hold_ref[hold_ref["process"] == "glacial"]
f_h = hold_ref[hold_ref["process"] == "fluvial"]
rg_h = pearsonr(g_h["log_rate"], g_h["log_time"])[0] if len(g_h) >= 3 else 0
rf_h = pearsonr(f_h["log_rate"], f_h["log_time"])[0] if len(f_h) >= 3 else 0
print(f"{rg_h - rf_h:.4f}")

print("\nThe validation rule was: |diff| > 0.0")
print("This means ANY non-zero difference counts as 'support'.")
print("This is a trivially easy rule to pass — it cannot fail.")
print("A proper rule would be something like: |diff| > 0.1 or similar.")

# Check what the next_test_rule says
print("\n\nNext test rule (from next_test_decision_rule_F3.py):")
rule_path = os.path.join(WORKSPACE, "output/evidence/next_test_decision_rule_F3.py")
with open(rule_path) as f:
    print(f.read())

# The finding statement says "No Detectable Difference" but the validation rule
# was set to "abs> 0.0" which means "any difference supports the claim"
# This is contradictory: the finding claims NO difference, but the rule
# accepts ANY difference as supporting evidence.
print("\n" + "=" * 70)
print("CRITICAL OBSERVATION")
print("=" * 70)
print("The finding claims 'No Detectable Difference' (a null result).")
print("But the validation rule was 'abs> 0.0' — which accepts any non-zero")
print("difference as supporting the claim. This is logically inconsistent.")
print("A null finding should have a rule like |diff| < 0.1 or similar,")
print("or the rule should test whether the holdout value falls within")
print("a prediction interval around zero.")
print()
print("The actual holdout diff (-0.026) is close to zero, which is consistent")
print("with the null finding. But the rule as specified cannot distinguish")
print("between a null result and a real effect — it passes for ANY value.")

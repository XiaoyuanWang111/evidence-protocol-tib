
import pandas as pd
import numpy as np
import os
import statsmodels.api as sm

WORKSPACE = "/path/to/runs/final/EarthScience_01_glacial_fluvial_erosion/s0/workspace"

glacial = pd.read_csv(os.path.join(WORKSPACE, "data/raw/glacial_erosion_Earth.tsv"), sep="\t")
nonglacial = pd.read_csv(os.path.join(WORKSPACE, "data/raw/nonglacial_erosion_Earth.tsv"), sep="\t")
glacial["process"] = "glacial"
nonglacial["process"] = "fluvial"

keep = ["Reference", "Methodology", "Type",
        "Erosion rate (mm/yr)", "Time interval (yr)", "Area (km2)", "process"]
df = pd.concat([glacial[keep], nonglacial[keep]], ignore_index=True)

df = df[df["Erosion rate (mm/yr)"] > 0]
df = df[df["Time interval (yr)"] > 0]
df = df[df["Area (km2)"] > 0]

df["log_rate"] = np.log10(df["Erosion rate (mm/yr)"])
df["log_time"] = np.log10(df["Time interval (yr)"])
df["log_area"] = np.log10(df["Area (km2)"])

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
            "log_area": float(grp["log_area"].median()),
            "process": list(grp["process"].mode())[0] if len(grp["process"].mode()) > 0 else "unknown",
            "methodology": list(grp["Methodology"].mode())[0] if len(grp["Methodology"].mode()) > 0 else "unknown",
        })
    return pd.DataFrame(rows)

all_ref = ref_agg(df)

# ── Deeper methodology analysis ──────────────────────────────────────────
print("=== Methodology composition ===")
print("Glacial references by methodology:")
print(all_ref[all_ref["process"]=="glacial"]["methodology"].value_counts())
print("\nFluvial references by methodology:")
print(all_ref[all_ref["process"]=="fluvial"]["methodology"].value_counts())

# ── Model with methodology control ───────────────────────────────────────
print("\n=== Linear model: log_rate ~ log_time + methodology + process ===")
X = pd.DataFrame()
X["log_time"] = all_ref["log_time"]
X["is_glacial"] = (all_ref["process"] == "glacial").astype(int)

# One-hot encode methodology (reference = Cosmogenic detrital, the most common fluvial method)
meth_dummies = pd.get_dummies(all_ref["methodology"], prefix="meth")
# Drop one to avoid multicollinearity
meth_dummies = meth_dummies.drop(columns=["meth_Cosmogenic detrital"])
X = pd.concat([X, meth_dummies], axis=1)
X = sm.add_constant(X)
y = all_ref["log_rate"]

model = sm.OLS(y, X).fit()
print(model.summary())
print(f"\nProcess coefficient (is_glacial) controlling for methodology and timescale: {model.params['is_glacial']:.4f}")
print(f"95% CI: {model.conf_int().loc['is_glacial'].values}")
print(f"p-value: {model.pvalues['is_glacial']:.6f}")

# ── Model with methodology × process interaction ─────────────────────────
print("\n=== Within-methodology gaps (detailed) ===")
for meth in ["Cosmogenic detrital", "Cosmogenic surface", "Volumetric"]:
    sub = all_ref[all_ref["methodology"] == meth]
    g = sub[sub["process"] == "glacial"]["log_rate"]
    f = sub[sub["process"] == "fluvial"]["log_rate"]
    if len(g) > 0 and len(f) > 0:
        gap = g.mean() - f.mean()
        print(f"\n{meth}:")
        print(f"  Glacial: n={len(g)}, mean_log={g.mean():.3f}, median_log={g.median():.3f}")
        print(f"  Fluvial: n={len(f)}, mean_log={f.mean():.3f}, median_log={f.median():.3f}")
        print(f"  Gap: {gap:.3f}")
        print(f"  Glacial median time: {10**sub[sub['process']=='glacial']['log_time'].median():.1e} yr")
        print(f"  Fluvial median time: {10**sub[sub['process']=='fluvial']['log_time'].median():.1e} yr")

# ── Model: log_rate ~ log_time + process + methodology (full control) ────
print("\n=== Model with full controls (log_time + methodology + process) ===")
# This time also include log_area
X2 = pd.DataFrame()
X2["log_time"] = all_ref["log_time"]
X2["log_area"] = all_ref["log_area"]
X2["is_glacial"] = (all_ref["process"] == "glacial").astype(int)
X2 = pd.concat([X2, meth_dummies], axis=1)
X2 = sm.add_constant(X2)

model2 = sm.OLS(y, X2).fit()
print(f"Process coefficient (is_glacial) with full controls: {model2.params['is_glacial']:.4f}")
print(f"95% CI: {model2.conf_int().loc['is_glacial'].values}")
print(f"p-value: {model2.pvalues['is_glacial']:.6f}")

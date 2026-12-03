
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

# ── T2: Control for timescale ────────────────────────────────────────────
print("=== T2: Process gap controlling for timescale ===")

# Linear model: log_rate ~ log_time + process
X = pd.DataFrame()
X["log_time"] = all_ref["log_time"]
X["is_glacial"] = (all_ref["process"] == "glacial").astype(int)
X = sm.add_constant(X)
y = all_ref["log_rate"]

model = sm.OLS(y, X).fit()
print(model.summary())

print(f"\nProcess coefficient (is_glacial) = {model.params['is_glacial']:.4f}")
print(f"95% CI: {model.conf_int().loc['is_glacial'].values}")
print(f"p-value: {model.pvalues['is_glacial']:.6f}")

# The raw gap
raw_gap = all_ref[all_ref["process"]=="glacial"]["log_rate"].mean() - all_ref[all_ref["process"]=="fluvial"]["log_rate"].mean()
print(f"\nRaw (unadjusted) gap: {raw_gap:.4f}")
print(f"Timescale-adjusted gap (process coeff): {model.params['is_glacial']:.4f}")
print(f"Reduction: {1 - model.params['is_glacial']/raw_gap:.1%}")

# ── Within timescale quartiles ───────────────────────────────────────────
print("\n=== Gap within timescale quartiles ===")
all_ref["time_quartile"] = pd.qcut(all_ref["log_time"], 4, labels=["Q1 (shortest)", "Q2", "Q3", "Q4 (longest)"])
for q in ["Q1 (shortest)", "Q2", "Q3", "Q4 (longest)"]:
    sub = all_ref[all_ref["time_quartile"] == q]
    g = sub[sub["process"] == "glacial"]["log_rate"]
    f = sub[sub["process"] == "fluvial"]["log_rate"]
    if len(g) > 0 and len(f) > 0:
        gap = g.mean() - f.mean()
        print(f"{q:20s}: glacial={len(g):3d}, fluvial={len(f):3d}, gap={gap:.3f}, "
              f"glacial_mean={g.mean():.3f}, fluvial_mean={f.mean():.3f}, "
              f"median_time_glacial={10**sub[sub['process']=='glacial']['log_time'].median():.1e}, "
              f"median_time_fluvial={10**sub[sub['process']=='fluvial']['log_time'].median():.1e}")

# ── Positive control ─────────────────────────────────────────────────────
print("\n=== Positive control: add 0.5 to glacial log_rates ===")
all_ref_pc = all_ref.copy()
mask_g = all_ref_pc["process"] == "glacial"
all_ref_pc.loc[mask_g, "log_rate"] = all_ref_pc.loc[mask_g, "log_rate"] + 0.5

X_pc = pd.DataFrame()
X_pc["log_time"] = all_ref_pc["log_time"]
X_pc["is_glacial"] = (all_ref_pc["process"] == "glacial").astype(int)
X_pc = sm.add_constant(X_pc)
model_pc = sm.OLS(all_ref_pc["log_rate"], X_pc).fit()
print(f"Process coefficient with +0.5 offset: {model_pc.params['is_glacial']:.4f} (expected ~{raw_gap + 0.5:.4f})")

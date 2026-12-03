
import pandas as pd
import numpy as np
import os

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

# ── T1: Stratify by methodology ──────────────────────────────────────────
print("=== T1: Within-methodology process gaps ===")
print(f"{'Methodology':<25} {'Glacial refs':<15} {'Fluvial refs':<15} {'Gap':<10} {'Glacial mean':<15} {'Fluvial mean':<15}")
print("-" * 95)

methodologies = all_ref["methodology"].unique()
for meth in sorted(methodologies):
    sub = all_ref[all_ref["methodology"] == meth]
    g = sub[sub["process"] == "glacial"]["log_rate"]
    f = sub[sub["process"] == "fluvial"]["log_rate"]
    if len(g) > 0 and len(f) > 0:
        gap = g.mean() - f.mean()
        print(f"{meth:<25} {len(g):<15} {len(f):<15} {gap:<10.3f} {g.mean():<15.3f} {f.mean():<15.3f}")
    else:
        print(f"{meth:<25} {len(g):<15} {len(f):<15} {'N/A':<10} {'N/A':<15} {'N/A':<15}")

# Overall gap for reference
g_all = all_ref[all_ref["process"]=="glacial"]["log_rate"]
f_all = all_ref[all_ref["process"]=="fluvial"]["log_rate"]
print(f"\nOverall gap (all refs): {g_all.mean() - f_all.mean():.3f}")

# ── Positive control: add 1.0 to glacial rates within each methodology ──
print("\n=== Positive control: add 1.0 log units to glacial rates ===")
all_ref_pc = all_ref.copy()
mask_g = all_ref_pc["process"] == "glacial"
all_ref_pc.loc[mask_g, "log_rate"] = all_ref_pc.loc[mask_g, "log_rate"] + 1.0

for meth in sorted(methodologies):
    sub = all_ref_pc[all_ref_pc["methodology"] == meth]
    g = sub[sub["process"] == "glacial"]["log_rate"]
    f = sub[sub["process"] == "fluvial"]["log_rate"]
    if len(g) > 0 and len(f) > 0:
        gap = g.mean() - f.mean()
        print(f"{meth:<25} gap = {gap:.3f} (expected ~1.0 + original gap)")

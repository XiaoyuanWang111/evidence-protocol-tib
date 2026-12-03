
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
            "type": list(grp["Type"].mode())[0] if len(grp["Type"].mode()) > 0 else "unknown",
        })
    return pd.DataFrame(rows)

all_ref = ref_agg(df)

# ── T3: Compare glacial to only "Fluvial" type (exclude "Subaerial") ────
print("=== T3: Glacial vs Fluvial-type only (excluding Subaerial) ===")

# Check the type distribution in the nonglacial references
print("Type distribution in nonglacial references:")
ng_ref = all_ref[all_ref["process"] == "fluvial"]
print(ng_ref["type"].value_counts())

# Glacial vs Fluvial-only (type = "Fluvial")
fluvial_only = ng_ref[ng_ref["type"] == "Fluvial"]
g = all_ref[all_ref["process"] == "glacial"]["log_rate"]
f_fluvial = fluvial_only["log_rate"]
gap_fluvial = g.mean() - f_fluvial.mean()
print(f"\nGlacial refs: {len(g)}")
print(f"Fluvial-type refs: {len(f_fluvial)}")
print(f"Mean log_rate glacial: {g.mean():.3f}")
print(f"Mean log_rate fluvial-type: {f_fluvial.mean():.3f}")
print(f"Gap (glacial vs fluvial-type only): {gap_fluvial:.3f}")

# Glacial vs Subaerial-only
sub_only = ng_ref[ng_ref["type"] == "Subaerial"]
f_sub = sub_only["log_rate"]
gap_sub = g.mean() - f_sub.mean()
print(f"\nSubaerial refs: {len(f_sub)}")
print(f"Mean log_rate subaerial: {f_sub.mean():.3f}")
print(f"Gap (glacial vs subaerial): {gap_sub:.3f}")

# Original gap (all nonglacial)
f_all = ng_ref["log_rate"]
gap_all = g.mean() - f_all.mean()
print(f"\nOriginal gap (glacial vs all nonglacial): {gap_all:.3f}")
print(f"Gap with fluvial-only: {gap_fluvial:.3f}")
print(f"Change: {(gap_fluvial - gap_all)/gap_all * 100:.1f}%")

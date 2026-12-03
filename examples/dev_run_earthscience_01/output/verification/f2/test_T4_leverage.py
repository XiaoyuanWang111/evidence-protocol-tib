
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

# ── T4: Leave-one-Reference-out ──────────────────────────────────────────
print("=== T4: Leave-one-Reference-out analysis ===")

g_all = all_ref[all_ref["process"]=="glacial"]["log_rate"]
f_all = all_ref[all_ref["process"]=="fluvial"]["log_rate"]
overall_gap = g_all.mean() - f_all.mean()
print(f"Overall gap: {overall_gap:.4f}")

gaps_loo = []
min_gap = float('inf')
min_ref = None
for ref in all_ref["Reference"]:
    sub = all_ref[all_ref["Reference"] != ref]
    g = sub[sub["process"]=="glacial"]["log_rate"]
    f = sub[sub["process"]=="fluvial"]["log_rate"]
    gap = g.mean() - f.mean()
    gaps_loo.append(gap)
    if gap < min_gap:
        min_gap = gap
        min_ref = ref

gaps_loo = np.array(gaps_loo)
print(f"Min gap after removing one ref: {min_gap:.4f} (removed: {min_ref})")
print(f"Max gap after removing one ref: {gaps_loo.max():.4f}")
print(f"Mean of LOO gaps: {gaps_loo.mean():.4f}")
print(f"SD of LOO gaps: {gaps_loo.std():.4f}")
print(f"All gaps > 0.5? {(gaps_loo > 0.5).all()}")
print(f"All gaps > 0.0? {(gaps_loo > 0.0).all()}")

# ── Trimmed analysis: remove 5% most extreme glacial references ──────────
print("\n=== Trimmed analysis ===")
# Sort glacial references by log_rate
glacial_refs = all_ref[all_ref["process"]=="glacial"].copy()
glacial_refs_sorted = glacial_refs.sort_values("log_rate")
n_trim = max(1, int(len(glacial_refs) * 0.05))
print(f"Trimming {n_trim} most extreme glacial references (5% of {len(glacial_refs)})")

# Remove lowest and highest
trimmed_glacial = glacial_refs_sorted.iloc[n_trim:-n_trim]
trimmed_all = pd.concat([trimmed_glacial, all_ref[all_ref["process"]=="fluvial"]])
g_trim = trimmed_all[trimmed_all["process"]=="glacial"]["log_rate"]
f_trim = trimmed_all[trimmed_all["process"]=="fluvial"]["log_rate"]
gap_trim = g_trim.mean() - f_trim.mean()
print(f"Trimmed gap (remove {n_trim} lowest + {n_trim} highest glacial): {gap_trim:.4f}")
print(f"Original gap: {overall_gap:.4f}")

# Also trim from both groups
fluvial_refs = all_ref[all_ref["process"]=="fluvial"].copy()
n_trim_f = max(1, int(len(fluvial_refs) * 0.05))
trimmed_fluvial = fluvial_refs.sort_values("log_rate").iloc[n_trim_f:-n_trim_f]
trimmed_both = pd.concat([trimmed_glacial, trimmed_fluvial])
g_both = trimmed_both[trimmed_both["process"]=="glacial"]["log_rate"]
f_both = trimmed_both[trimmed_both["process"]=="fluvial"]["log_rate"]
gap_both = g_both.mean() - f_both.mean()
print(f"Trimmed both groups: {gap_both:.4f}")

# ── Positive control: add one extreme glacial outlier ────────────────────
print("\n=== Positive control: add extreme glacial outlier ===")
all_ref_pc = all_ref.copy()
# Add a reference with very high log_rate
outlier_row = all_ref_pc[all_ref_pc["process"]=="glacial"].iloc[0].copy()
outlier_row["log_rate"] = 5.0  # 100,000 mm/yr
outlier_row["Reference"] = "OUTLIER_TEST"
all_ref_pc = pd.concat([all_ref_pc, pd.DataFrame([outlier_row])], ignore_index=True)
g_pc = all_ref_pc[all_ref_pc["process"]=="glacial"]["log_rate"]
f_pc = all_ref_pc[all_ref_pc["process"]=="fluvial"]["log_rate"]
gap_pc = g_pc.mean() - f_pc.mean()
print(f"Gap with extreme outlier: {gap_pc:.4f}")
print(f"Change from original: {gap_pc - overall_gap:.4f}")

# LOO on this - removing the outlier should bring it back
sub = all_ref_pc[all_ref_pc["Reference"] != "OUTLIER_TEST"]
g_sub = sub[sub["process"]=="glacial"]["log_rate"]
f_sub = sub[sub["process"]=="fluvial"]["log_rate"]
gap_sub = g_sub.mean() - f_sub.mean()
print(f"Gap after removing outlier: {gap_sub:.4f} (should match original)")

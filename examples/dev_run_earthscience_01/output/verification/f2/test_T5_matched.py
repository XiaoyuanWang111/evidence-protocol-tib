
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

# ── The most severe test: compare within the same methodology × timescale bin ──
# The only methodology with substantial numbers of both glacial and fluvial refs is Volumetric
# Let's look at Volumetric in detail

print("=== Volumetric-only analysis ===")
vol = all_ref[all_ref["methodology"] == "Volumetric"]
g_vol = vol[vol["process"] == "glacial"]["log_rate"]
f_vol = vol[vol["process"] == "fluvial"]["log_rate"]
print(f"Glacial volumetric: n={len(g_vol)}, mean_log={g_vol.mean():.3f}")
print(f"Fluvial volumetric: n={len(f_vol)}, mean_log={f_vol.mean():.3f}")
print(f"Gap: {g_vol.mean() - f_vol.mean():.3f}")

# Within timescale bins for Volumetric
vol["time_bin"] = pd.qcut(vol["log_time"], 3, labels=["short", "medium", "long"])
print("\nVolumetric gap by timescale bin:")
for b in ["short", "medium", "long"]:
    sub = vol[vol["time_bin"] == b]
    g = sub[sub["process"] == "glacial"]["log_rate"]
    f = sub[sub["process"] == "fluvial"]["log_rate"]
    if len(g) > 0 and len(f) > 0:
        gap = g.mean() - f.mean()
        print(f"  {b}: glacial={len(g)}, fluvial={len(f)}, gap={gap:.3f}, "
              f"glacial_mean={g.mean():.3f}, fluvial_mean={f.mean():.3f}, "
              f"glacial_med_time={10**sub[sub['process']=='glacial']['log_time'].median():.1e}, "
              f"fluvial_med_time={10**sub[sub['process']=='fluvial']['log_time'].median():.1e}")

# ── Permutation test within Volumetric only ──────────────────────────────
print("\n=== Permutation test within Volumetric only ===")
rng = np.random.default_rng(42)
n_perm = 10000
obs_gap = g_vol.mean() - f_vol.mean()
all_vals = np.concatenate([g_vol.values, f_vol.values])
ng, nf = len(g_vol), len(f_vol)
null_gaps = np.array([np.mean(rng.choice(all_vals, ng, replace=False)) - 
                       np.mean(rng.choice(all_vals, nf, replace=False)) 
                       for _ in range(n_perm)])
# Actually, proper permutation: shuffle labels
null_gaps2 = np.array([
    np.mean(all_vals[rng.permutation(len(all_vals))[:ng]]) - 
    np.mean(all_vals[rng.permutation(len(all_vals))[ng:]])
    for _ in range(n_perm)
])
p_val = (1 + np.sum(null_gaps2 >= obs_gap)) / (n_perm + 1)
print(f"Observed gap (Volumetric): {obs_gap:.4f}")
print(f"Null mean: {null_gaps2.mean():.4f}, Null SD: {null_gaps2.std():.4f}")
print(f"Permutation p-value: {p_val:.6f}")

# ── Now the critical question: what about Cosmogenic detrital? ────────────
print("\n=== Cosmogenic detrital analysis ===")
cd = all_ref[all_ref["methodology"] == "Cosmogenic detrital"]
g_cd = cd[cd["process"] == "glacial"]["log_rate"]
f_cd = cd[cd["process"] == "fluvial"]["log_rate"]
print(f"Glacial CD: n={len(g_cd)}, mean_log={g_cd.mean():.3f}")
print(f"Fluvial CD: n={len(f_cd)}, mean_log={f_cd.mean():.3f}")
print(f"Gap: {g_cd.mean() - f_cd.mean():.3f}")
print("(Only 4 glacial CD references - too few for reliable inference)")

# ── What if we restrict to the most comparable subsets? ──────────────────
# Volumetric measurements only (the only method with decent N in both groups)
print("\n=== Summary: Key comparisons ===")
print(f"1. Overall gap (all refs): {all_ref[all_ref['process']=='glacial']['log_rate'].mean() - all_ref[all_ref['process']=='fluvial']['log_rate'].mean():.3f}")
print(f"2. Volumetric-only gap: {obs_gap:.3f}")
print(f"3. Cosmogenic detrital gap: {g_cd.mean() - f_cd.mean():.3f} (only 4 glacial refs)")
print(f"4. Cosmogenic surface gap: {all_ref[all_ref['methodology']=='Cosmogenic surface'].groupby('process')['log_rate'].mean().diff().iloc[-1]:.3f}")

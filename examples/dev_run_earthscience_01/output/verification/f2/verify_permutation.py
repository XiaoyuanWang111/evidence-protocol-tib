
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

# Re-run the permutation test properly
rng = np.random.default_rng(42)
n_boot = 10000

g = all_ref[all_ref["process"]=="glacial"]["log_rate"].values
f = all_ref[all_ref["process"]=="fluvial"]["log_rate"].values
obs_gap = float(np.mean(g) - np.mean(f))
all_vals = np.concatenate([g, f])
ng, nf = len(g), len(f)

# Proper permutation: shuffle the process labels
null_gap = np.zeros(n_boot)
for i in range(n_boot):
    perm = rng.permutation(all_vals)
    null_gap[i] = np.mean(perm[:ng]) - np.mean(perm[ng:])

p_val = (1 + np.sum(null_gap >= obs_gap)) / (n_boot + 1)
print(f"Observed gap: {obs_gap:.4f}")
print(f"Null mean: {null_gap.mean():.4f}")
print(f"Null SD: {null_gap.std():.4f}")
print(f"p-value (one-sided, glacial > fluvial): {p_val:.6f}")
print(f"Max null gap: {null_gap.max():.4f}")
print(f"Observed gap is {obs_gap/null_gap.std():.1f} null SDs above null mean")

# Check the agent's code - it used a slightly different permutation
# (two separate permutations instead of one shuffle)
print("\n=== Agent's permutation method ===")
null_gap2 = np.array([np.mean(rng.permutation(all_vals)[:ng]) - np.mean(rng.permutation(all_vals)[ng:]) for _ in range(n_boot)])
p_val2 = (1 + np.sum(null_gap2 >= obs_gap)) / (n_boot + 1)
print(f"Agent's method: p = {p_val2:.6f}")

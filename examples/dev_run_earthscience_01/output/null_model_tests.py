# output/null_model_tests.py -- Permutation test null model comparisons for all findings.
# Appended to evkit records only; does not modify existing locked findings.
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
import json
import os

glacial = pd.read_csv("data/raw/glacial_erosion_Earth.tsv", sep="\t")
nonglacial = pd.read_csv("data/raw/nonglacial_erosion_Earth.tsv", sep="\t")
glacial["process"] = "glacial"
nonglacial["process"] = "fluvial"

keep = ["Reference", "Erosion rate (mm/yr)", "Time interval (yr)", "Area (km2)", "process"]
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
        rows.append({"Reference": ref, "log_rate": float(grp["log_rate"].median()),
                     "log_time": float(grp["log_time"].median()),
                     "log_area": float(grp["log_area"].median()),
                     "process": list(grp["process"].mode())[0]})
    return pd.DataFrame(rows)

all_ref = ref_agg(df)
rng = np.random.default_rng(42)
n_boot = 10000
results = {}

# F1
obs_r1 = pearsonr(all_ref["log_rate"], all_ref["log_time"])[0]
null_r1 = np.array([pearsonr(all_ref["log_rate"], rng.permutation(all_ref["log_time"].values))[0] for _ in range(n_boot)])
p1 = (1 + np.sum(null_r1 <= obs_r1)) / (n_boot + 1)
results["F1"] = {"statistic": "pearson_r", "observed": obs_r1, "null_mean": float(np.mean(null_r1)),
                  "null_sd": float(np.std(null_r1)), "p_value": p1, "n_permutations": n_boot}

# F1 partial
r_yt = pearsonr(all_ref["log_rate"], all_ref["log_time"])[0]
r_ya = pearsonr(all_ref["log_rate"], all_ref["log_area"])[0]
r_at = pearsonr(all_ref["log_area"], all_ref["log_time"])[0]
r_partial = (r_yt - r_ya * r_at) / (((1 - r_ya**2) * (1 - r_at**2))**0.5)
from scipy.stats import t as t_dist
n = len(all_ref)
t_val = r_partial * ((n - 3) / (1 - r_partial**2))**0.5
p_partial = 2 * t_dist.sf(abs(t_val), n - 3)
results["F1_partial"] = {"statistic": "partial_r_log_time_given_log_area", "observed": r_partial,
                         "t_statistic": t_val, "p_value": p_partial, "df": n - 3}

# F2
g = all_ref[all_ref["process"]=="glacial"]["log_rate"].values
f = all_ref[all_ref["process"]=="fluvial"]["log_rate"].values
obs_gap = float(np.mean(g) - np.mean(f))
all_vals = np.concatenate([g, f])
ng, nf = len(g), len(f)
null_gap = np.array([np.mean(rng.permutation(all_vals)[:ng]) - np.mean(rng.permutation(all_vals)[ng:]) for _ in range(n_boot)])
p2 = (1 + np.sum(null_gap >= obs_gap)) / (n_boot + 1)
results["F2"] = {"statistic": "mean_log_rate_gap_glacial_minus_fluvial", "observed": obs_gap,
                  "null_mean": float(np.mean(null_gap)), "null_sd": float(np.std(null_gap)),
                  "p_value": p2, "n_permutations": n_boot}

# F3
gmask = all_ref["process"].values == "glacial"
rg = pearsonr(all_ref.loc[gmask, "log_rate"], all_ref.loc[gmask, "log_time"])[0]
rf = pearsonr(all_ref.loc[~gmask, "log_rate"], all_ref.loc[~gmask, "log_time"])[0]
obs_diff = rg - rf
y_all = all_ref["log_rate"].values
x_all = all_ref["log_time"].values
null_diff = np.array([
    pearsonr(y_all[gmask], rng.permutation(x_all)[gmask])[0] -
    pearsonr(y_all[~gmask], rng.permutation(x_all)[~gmask])[0]
    for _ in range(n_boot)
])
p3 = (1 + np.sum(np.abs(null_diff) >= np.abs(obs_diff))) / (n_boot + 1)
results["F3"] = {"statistic": "glacial_pearson_r_minus_fluvial_pearson_r", "observed": obs_diff,
                  "null_mean": float(np.mean(null_diff)), "null_sd": float(np.std(null_diff)),
                  "p_value": p3, "n_permutations": n_boot}

# F4
obs_r4 = pearsonr(all_ref["log_rate"], all_ref["log_area"])[0]
null_r4 = np.array([pearsonr(all_ref["log_rate"], rng.permutation(all_ref["log_area"].values))[0] for _ in range(n_boot)])
p4 = (1 + np.sum(null_r4 >= obs_r4)) / (n_boot + 1)
results["F4"] = {"statistic": "pearson_r_log_rate_vs_log_area", "observed": obs_r4,
                  "null_mean": float(np.mean(null_r4)), "null_sd": float(np.std(null_r4)),
                  "p_value": p4, "n_permutations": n_boot}

# Save
os.makedirs("output/evidence", exist_ok=True)
with open("output/evidence/null_model_permutation_tests.json", "w") as fh:
    json.dump(results, fh, indent=2)

print("Null model permutation tests complete.")
for k, v in results.items():
    print(f"  {k}: observed={v.get('observed', 'N/A'):.3f}, p={v.get('p_value', 'N/A'):.6f}")

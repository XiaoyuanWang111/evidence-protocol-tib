
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

# Load data
glacial = pd.read_csv("data/raw/glacial_erosion_Earth.tsv", sep="\t")
nonglacial = pd.read_csv("data/raw/nonglacial_erosion_Earth.tsv", sep="\t")
glacial["process"] = "glacial"
nonglacial["process"] = "fluvial"

keep = ["Reference", "Methodology", "Type",
        "Erosion rate (mm/yr)", "Time interval (yr)", "Area (km2)", "process"]
df = pd.concat([glacial[keep], nonglacial[keep]], ignore_index=True)

# Quality filter (same as agent)
df = df[df["Erosion rate (mm/yr)"] > 0]
df = df[df["Time interval (yr)"] > 0]
df = df[df["Area (km2)"] > 0]

df["log_rate"] = np.log10(df["Erosion rate (mm/yr)"])
df["log_time"] = np.log10(df["Time interval (yr)"])
df["log_area"] = np.log10(df["Area (km2)"])

# Winsorize at ±5 SD
mean_lr = df["log_rate"].mean()
std_lr = df["log_rate"].std()
df["log_rate"] = df["log_rate"].clip(mean_lr - 5 * std_lr, mean_lr + 5 * std_lr)

# Aggregate to Reference level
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
print(f"Total references: {len(all_ref)}")

# Overall correlation
r_overall, p_overall = pearsonr(all_ref["log_rate"], all_ref["log_time"])
print(f"\nOverall Pearson r = {r_overall:.4f} (p = {p_overall:.6f})")

# Methodology breakdown
print("\n=== Methodology breakdown ===")
method_counts = all_ref["methodology"].value_counts()
print(f"Methodologies: {method_counts.to_dict()}")

results = []
for method in all_ref["methodology"].unique():
    sub = all_ref[all_ref["methodology"] == method]
    n = len(sub)
    if n >= 5:
        r, p = pearsonr(sub["log_rate"], sub["log_time"])
        rho, p_rho = spearmanr(sub["log_rate"], sub["log_time"])
        time_range = sub["log_time"].max() - sub["log_time"].min()
        results.append({
            "method": method,
            "n": n,
            "pearson_r": r,
            "p_value": p,
            "spearman_rho": rho,
            "log_time_range": time_range,
            "mean_log_time": sub["log_time"].mean(),
            "mean_log_rate": sub["log_rate"].mean()
        })
        print(f"\n{method} (n={n}):")
        print(f"  Pearson r = {r:.4f} (p={p:.6f})")
        print(f"  Spearman ρ = {rho:.4f}")
        print(f"  log_time range = {time_range:.2f} decades")
        print(f"  mean log_time = {sub['log_time'].mean():.2f}, mean log_rate = {sub['log_rate'].mean():.2f}")
    else:
        print(f"\n{method} (n={n}): too few for correlation")

# Also check: which methods span the widest timescale range?
print("\n\n=== Methods sorted by timescale range ===")
results_df = pd.DataFrame(results)
results_df = results_df.sort_values("log_time_range", ascending=False)
print(results_df.to_string(index=False))

# Check if the correlation is consistent across methods
# Weighted average of within-method correlations (Fisher z-transform)
from scipy.stats import fisherz as _fisherz
import warnings

def fisher_z(r):
    return np.arctanh(r)

def inv_fisher_z(z):
    return np.tanh(z)

z_vals = []
weights = []
for _, row in results_df.iterrows():
    if row["n"] >= 5 and not np.isnan(row["pearson_r"]):
        z = fisher_z(row["pearson_r"])
        # Weight by n-3 (inverse variance)
        w = row["n"] - 3
        z_vals.append(z)
        weights.append(w)

if len(z_vals) > 0:
    z_weighted = np.average(z_vals, weights=weights)
    r_weighted = inv_fisher_z(z_weighted)
    print(f"\nWeighted average within-method r = {r_weighted:.4f}")
    
    # Heterogeneity test (Q statistic)
    z_bar = z_weighted
    Q = np.sum([w * (z - z_bar)**2 for z, w in zip(z_vals, weights)])
    df_q = len(z_vals) - 1
    from scipy.stats import chi2
    p_het = 1 - chi2.cdf(Q, df_q)
    print(f"Heterogeneity Q = {Q:.2f}, df = {df_q}, p = {p_het:.4f}")
    if p_het < 0.05:
        print("Significant heterogeneity: methods give different correlations!")
    else:
        print("No significant heterogeneity: correlations are consistent across methods.")
else:
    print("Not enough methods with sufficient data for meta-analysis.")

print("\n\n=== Key finding ===")
print(f"Overall r = {r_overall:.4f}")
print(f"Within-method weighted r = {r_weighted:.4f}" if len(z_vals) > 0 else "N/A")

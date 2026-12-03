
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, f_oneway, kruskal
import os

WORKSPACE = "/path/to/runs/final/EarthScience_01_glacial_fluvial_erosion/s0/workspace"

# Load data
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
print(f"Total references: {len(all_ref)}")

# Exclude "Relief" (only 1 reference)
all_ref = all_ref[all_ref["methodology"] != "Relief"].copy()
print(f"After excluding Relief: {len(all_ref)} references")

# ── Check: is methodology correlated with timescale? ──
print("\n=== Methodology vs timescale ===")
for method in all_ref["methodology"].unique():
    sub = all_ref[all_ref["methodology"] == method]
    print(f"{method}: mean log_time = {sub['log_time'].mean():.2f}, "
          f"sd = {sub['log_time'].std():.2f}, n = {len(sub)}")

# ANOVA: does log_time differ by methodology?
from scipy.stats import f_oneway
groups = [all_ref[all_ref["methodology"] == m]["log_time"].values for m in all_ref["methodology"].unique()]
f_stat, p_anova = f_oneway(*groups)
print(f"\nANOVA: log_time ~ methodology: F = {f_stat:.2f}, p = {p_anova:.6f}")

# Kruskal-Wallis (non-parametric)
h_stat, p_kw = kruskal(*groups)
print(f"Kruskal-Wallis: H = {h_stat:.2f}, p = {p_kw:.6f}")

# ── Partial correlation controlling for methodology ──
# Use dummy variables for methodology
method_dummies = pd.get_dummies(all_ref["methodology"], drop_first=True)

# Residualize log_rate and log_time on methodology dummies
from sklearn.linear_model import LinearRegression

X = method_dummies.values
y_rate = all_ref["log_rate"].values
y_time = all_ref["log_time"].values

reg_rate = LinearRegression().fit(X, y_rate)
reg_time = LinearRegression().fit(X, y_time)

resid_rate = y_rate - reg_rate.predict(X)
resid_time = y_time - reg_time.predict(X)

r_partial_method, p_partial_method = pearsonr(resid_rate, resid_time)
print(f"\nPartial correlation (log_rate, log_time | methodology): r = {r_partial_method:.4f}, p = {p_partial_method:.6f}")

# Also compute partial correlation using the formula
# r_xy.z = (r_xy - r_xz * r_yz) / sqrt((1-r_xz^2)*(1-r_yz^2))
# where z is a set of dummy variables - we use the multiple correlation R

# ── Also check: overall correlation on the subset (excluding Relief) ──
r_overall, p_overall = pearsonr(all_ref["log_rate"], all_ref["log_time"])
print(f"\nOverall r (excl. Relief) = {r_overall:.4f}, p = {p_overall:.6f}")

# ── Within-method correlations (reprise) ──
print("\n=== Within-method correlations ===")
for method in all_ref["methodology"].unique():
    sub = all_ref[all_ref["methodology"] == method]
    n = len(sub)
    if n >= 5:
        r, p = pearsonr(sub["log_rate"], sub["log_time"])
        print(f"{method} (n={n}): r = {r:.4f}, p = {p:.6f}")

# ── Key question: what is the correlation between method and timescale? ──
# Let's quantify how much of timescale variation is explained by methodology
reg_time_full = LinearRegression().fit(X, y_time)
r2_method_time = reg_time_full.score(X, y_time)
print(f"\nR² of log_time ~ methodology dummies: {r2_method_time:.4f}")
print(f"This means {r2_method_time*100:.1f}% of timescale variation is between-method.")

# Similarly for rate
r2_method_rate = reg_rate.score(X, y_rate)
print(f"R² of log_rate ~ methodology dummies: {r2_method_rate:.4f}")

# ── Positive control: simulate data where correlation is entirely between-method ──
print("\n\n=== Positive control ===")
np.random.seed(42)
n_sim = 366
# Create 4 groups with different means but no within-group correlation
groups_sim = np.array([0]*150 + [1]*169 + [2]*29 + [3]*17)  # same sizes as methods
np.random.shuffle(groups_sim)

# Group means for time and rate (like the real data)
group_time_means = {0: 1.0, 1: 4.0, 2: 4.7, 3: 6.6}
group_rate_means = {0: -0.5, 1: -1.1, 2: -1.9, 3: -0.3}

time_sim = np.array([group_time_means[g] + np.random.normal(0, 0.5) for g in groups_sim])
rate_sim = np.array([group_rate_means[g] + np.random.normal(0, 0.3) for g in groups_sim])

r_sim, _ = pearsonr(rate_sim, time_sim)
print(f"Simulated overall r (between-method effect only): {r_sim:.4f}")

# Within-group correlations
for g in range(4):
    mask = groups_sim == g
    if mask.sum() >= 5:
        r_g, _ = pearsonr(rate_sim[mask], time_sim[mask])
        print(f"  Group {g} within-group r: {r_g:.4f}")

# Partial correlation controlling for group
X_sim = pd.get_dummies(groups_sim, drop_first=True).values
reg_r_sim = LinearRegression().fit(X_sim, rate_sim)
reg_t_sim = LinearRegression().fit(X_sim, time_sim)
resid_r_sim = rate_sim - reg_r_sim.predict(X_sim)
resid_t_sim = time_sim - reg_t_sim.predict(X_sim)
r_partial_sim, _ = pearsonr(resid_r_sim, resid_t_sim)
print(f"Partial r controlling for group: {r_partial_sim:.4f}")
print("(Should be near 0 since there's no within-group correlation)")

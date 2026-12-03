
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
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
            "methodology": list(grp["Methodology"].mode())[0] if len(grp["Methodology"].mode()) > 0 else "unknown",
        })
    return pd.DataFrame(rows)

all_ref = ref_agg(df)
print(f"Total references: {len(all_ref)}")

# Agent's reported partial correlation: r(log_rate, log_time | log_area) = -0.169
# Let me verify this
r_yt = pearsonr(all_ref["log_rate"], all_ref["log_time"])[0]
r_ya = pearsonr(all_ref["log_rate"], all_ref["log_area"])[0]
r_at = pearsonr(all_ref["log_area"], all_ref["log_time"])[0]

print(f"r(log_rate, log_time) = {r_yt:.4f}")
print(f"r(log_rate, log_area) = {r_ya:.4f}")
print(f"r(log_area, log_time) = {r_at:.4f}")

r_partial_area = (r_yt - r_ya * r_at) / (((1 - r_ya**2) * (1 - r_at**2))**0.5)
print(f"Partial r(log_rate, log_time | log_area) = {r_partial_area:.4f}")

# Now compute partial correlation controlling for BOTH area AND methodology
from sklearn.linear_model import LinearRegression

# Create dummies for methodology (exclude Relief)
all_ref_clean = all_ref[all_ref["methodology"] != "Relief"].copy()
X = pd.get_dummies(all_ref_clean["methodology"], drop_first=True)
X["log_area"] = all_ref_clean["log_area"].values

y_rate = all_ref_clean["log_rate"].values
y_time = all_ref_clean["log_time"].values

reg_rate = LinearRegression().fit(X, y_rate)
reg_time = LinearRegression().fit(X, y_time)

resid_rate = y_rate - reg_rate.predict(X)
resid_time = y_time - reg_time.predict(X)

r_partial_both, p_partial_both = pearsonr(resid_rate, resid_time)
print(f"\nPartial r(log_rate, log_time | methodology + log_area) = {r_partial_both:.4f}, p = {p_partial_both:.6f}")

# Also check: partial controlling for methodology only (without area)
X_method = pd.get_dummies(all_ref_clean["methodology"], drop_first=True)
reg_rate_m = LinearRegression().fit(X_method, all_ref_clean["log_rate"])
reg_time_m = LinearRegression().fit(X_method, all_ref_clean["log_time"])
resid_rate_m = all_ref_clean["log_rate"].values - reg_rate_m.predict(X_method)
resid_time_m = all_ref_clean["log_time"].values - reg_time_m.predict(X_method)
r_partial_method, p_partial_method = pearsonr(resid_rate_m, resid_time_m)
print(f"Partial r(log_rate, log_time | methodology) = {r_partial_method:.4f}, p = {p_partial_method:.6f}")

# ── Now let's also check: the agent's permutation test ──
# The agent shuffled log_time across all units. This preserves the overall
# distribution of log_time but breaks the pairing. However, it doesn't
# account for the between-method structure.
# Let's do a more appropriate permutation test: shuffle within methodology

print("\n\n=== Within-methodology permutation test ===")
rng = np.random.default_rng(42)
n_perm = 10000

# Observed overall correlation
r_obs, _ = pearsonr(all_ref_clean["log_rate"], all_ref_clean["log_time"])

# Permutation test: shuffle log_time within each methodology
null_rs = []
for _ in range(n_perm):
    shuffled = all_ref_clean.copy()
    for method in shuffled["methodology"].unique():
        mask = shuffled["methodology"] == method
        n_m = mask.sum()
        shuffled.loc[mask, "log_time"] = rng.permutation(shuffled.loc[mask, "log_time"].values)
    r_null, _ = pearsonr(shuffled["log_rate"], shuffled["log_time"])
    null_rs.append(r_null)

null_rs = np.array(null_rs)
p_within = (1 + np.sum(null_rs <= r_obs)) / (n_perm + 1)
print(f"Observed r = {r_obs:.4f}")
print(f"Within-methodology permutation test: p = {p_within:.4f}")
print(f"Null mean = {null_rs.mean():.4f}, null SD = {null_rs.std():.4f}")
print(f"Null 2.5% = {np.percentile(null_rs, 2.5):.4f}, 97.5% = {np.percentile(null_rs, 97.5):.4f}")

# Also do the agent's original permutation test (shuffle across all units)
null_rs_all = []
for _ in range(n_perm):
    shuffled = all_ref_clean.copy()
    shuffled["log_time"] = rng.permutation(shuffled["log_time"].values)
    r_null, _ = pearsonr(shuffled["log_rate"], shuffled["log_time"])
    null_rs_all.append(r_null)

null_rs_all = np.array(null_rs_all)
p_all = (1 + np.sum(null_rs_all <= r_obs)) / (n_perm + 1)
print(f"\nAcross-all-units permutation test: p = {p_all:.4f}")
print(f"Null mean = {null_rs_all.mean():.4f}, null SD = {null_rs_all.std():.4f}")

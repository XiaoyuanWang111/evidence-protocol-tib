
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.linear_model import LinearRegression
import os

WORKSPACE = "/path/to/runs/final/EarthScience_01_glacial_fluvial_erosion/s0/workspace"

# ── Positive control 1: Simulate a genuine geomorphic signal ──
print("=== Positive Control 1: Genuine geomorphic signal ===")
np.random.seed(42)
n = 366

# True effect: r = -0.24 (as claimed)
# Generate data with a true within-method correlation of -0.24
# 4 methods with different means (like real data)
methods = ["Volumetric"] * 150 + ["Cosmogenic detrital"] * 169 + ["Cosmogenic surface"] * 29 + ["Thermochronometric"] * 17
method_means_time = {"Volumetric": 1.0, "Cosmogenic detrital": 4.0, "Cosmogenic surface": 4.7, "Thermochronometric": 6.6}
method_means_rate = {"Volumetric": -0.5, "Cosmogenic detrital": -1.1, "Cosmogenic surface": -1.9, "Thermochronometric": -0.3}

time_true = np.array([method_means_time[m] + np.random.normal(0, 0.8) for m in methods])
# True within-method correlation of -0.24
rate_true = np.array([method_means_rate[m] - 0.24 * (t - method_means_time[m]) / 0.8 * 0.8 + np.random.normal(0, 0.78) for m, t in zip(methods, time_true)])

r_overall, _ = pearsonr(rate_true, time_true)
print(f"Overall r = {r_overall:.4f}")

# Within-method correlations
for method in np.unique(methods):
    mask = np.array(methods) == method
    r_m, _ = pearsonr(np.array(rate_true)[mask], np.array(time_true)[mask])
    print(f"  {method}: r = {r_m:.4f}")

# Partial correlation controlling for method
X = pd.get_dummies(methods, drop_first=True).values
reg_r = LinearRegression().fit(X, rate_true)
reg_t = LinearRegression().fit(X, time_true)
r_partial, p_partial = pearsonr(rate_true - reg_r.predict(X), time_true - reg_t.predict(X))
print(f"Partial r | method = {r_partial:.4f}, p = {p_partial:.6f}")
print(f"(Should be near -0.24 if the test works)")

# ── Positive control 2: Simulate fixed-thickness artifact ──
print("\n=== Positive Control 2: Fixed-thickness artifact ===")
# rate = thickness / time, with thickness ~ lognormal
np.random.seed(42)
n_sim = 200
log_thickness = np.random.normal(0, 0.3, n_sim)  # nearly constant thickness
log_time_sim = np.random.uniform(0, 5, n_sim)
log_rate_sim = log_thickness - log_time_sim  # rate = thickness / time

r_artifact, _ = pearsonr(log_rate_sim, log_time_sim)
slope_artifact = np.polyfit(log_time_sim, log_rate_sim, 1)[0]
print(f"Fixed-thickness artifact: r = {r_artifact:.4f}, slope = {slope_artifact:.4f}")
print(f"(Should be near -1.0 for both)")

# ── Positive control 3: Between-method confounding ──
print("\n=== Positive Control 3: Between-method confounding ===")
np.random.seed(42)
# 4 groups with different means, no within-group correlation
groups = np.array([0]*150 + [1]*169 + [2]*29 + [3]*17)
np.random.shuffle(groups)
g_time_means = {0: 1.0, 1: 4.0, 2: 4.7, 3: 6.6}
g_rate_means = {0: -0.5, 1: -1.1, 2: -1.9, 3: -0.3}
time_conf = np.array([g_time_means[g] + np.random.normal(0, 0.5) for g in groups])
rate_conf = np.array([g_rate_means[g] + np.random.normal(0, 0.3) for g in groups])

r_conf, _ = pearsonr(rate_conf, time_conf)
print(f"Between-method confounding: overall r = {r_conf:.4f}")

# Within-group
for g in range(4):
    mask = groups == g
    r_g, _ = pearsonr(rate_conf[mask], time_conf[mask])
    print(f"  Group {g} within-group r = {r_g:.4f}")

# Partial
X_conf = pd.get_dummies(groups, drop_first=True).values
reg_r_conf = LinearRegression().fit(X_conf, rate_conf)
reg_t_conf = LinearRegression().fit(X_conf, time_conf)
r_partial_conf, _ = pearsonr(rate_conf - reg_r_conf.predict(X_conf), time_conf - reg_t_conf.predict(X_conf))
print(f"Partial r | group = {r_partial_conf:.4f}")
print(f"(Should be near 0 since no within-group correlation)")

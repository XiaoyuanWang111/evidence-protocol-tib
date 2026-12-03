# output/generate_figures.py -- Generate publication-quality figures for the erosion rate analysis
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os

os.makedirs("output/figures", exist_ok=True)

glacial = pd.read_csv("data/raw/glacial_erosion_Earth.tsv", sep="\t")
nonglacial = pd.read_csv("data/raw/nonglacial_erosion_Earth.tsv", sep="\t")
glacial["process"] = "glacial"
nonglacial["process"] = "fluvial"

keep = ["Reference", "Methodology", "Type",
        "Erosion rate (mm/yr)", "Time interval (yr)", "process"]
df = pd.concat([glacial[keep], nonglacial[keep]], ignore_index=True)

df = df[df["Erosion rate (mm/yr)"] > 0]
df = df[df["Time interval (yr)"] > 0]

df["log_rate"] = np.log10(df["Erosion rate (mm/yr)"])
df["log_time"] = np.log10(df["Time interval (yr)"])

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
            "process": list(grp["process"].mode())[0],
            "methodology": list(grp["Methodology"].mode())[0],
        })
    return pd.DataFrame(rows)

all_ref = ref_agg(df)

# Color scheme
colors = {"glacial": "#1f77b4", "fluvial": "#d62728"}
method_colors = {
    "Volumetric": "#2ca02c",
    "Cosmogenic detrital": "#ff7f0e",
    "Cosmogenic surface": "#9467bd",
    "Thermochronometric": "#8c564b",
    "Relief": "#e377c2",
}

# ── Figure 1: Rate vs Timescale, color by process ─────────────────────────
fig, ax = plt.subplots(figsize=(8, 6))
for proc in ["glacial", "fluvial"]:
    sub = all_ref[all_ref["process"] == proc]
    ax.scatter(sub["log_time"], sub["log_rate"], c=colors[proc], label=proc.title(),
               alpha=0.5, edgecolors="none", s=30)
    # Regression line
    from numpy.polynomial import polynomial as P
    if len(sub) > 3:
        xx = np.linspace(sub["log_time"].min(), sub["log_time"].max(), 100)
        coeffs = P.polyfit(sub["log_time"], sub["log_rate"], 1)
        ax.plot(xx, P.polyval(xx, coeffs), color=colors[proc], linewidth=2,
                label=f"{proc.title()} fit (r={all_ref[all_ref['process']==proc]['log_rate'].corr(all_ref[all_ref['process']==proc]['log_time']):.2f})")

ax.set_xlabel("log₁₀(Time interval) [yr]", fontsize=12)
ax.set_ylabel("log₁₀(Erosion rate) [mm/yr]", fontsize=12)
ax.set_title("Erosion Rate vs. Observation Timescale by Process", fontsize=14)
ax.legend(fontsize=10)
fig.tight_layout()
fig.savefig("output/figures/figure1_rate_vs_timescale_by_process.png", dpi=150)
plt.close(fig)
print("Figure 1 saved.")

# ── Figure 2: Rate vs Timescale, color by Methodology ─────────────────────
fig, ax = plt.subplots(figsize=(8, 6))
for meth in all_ref["methodology"].unique():
    sub = all_ref[all_ref["methodology"] == meth]
    c = method_colors.get(meth, "#333333")
    ax.scatter(sub["log_time"], sub["log_rate"], c=c, label=meth,
               alpha=0.5, edgecolors="none", s=30)
    if len(sub) > 3:
        xx = np.linspace(sub["log_time"].min(), sub["log_time"].max(), 100)
        coeffs = np.polyfit(sub["log_time"], sub["log_rate"], 1)
        ax.plot(xx, np.polyval(coeffs, xx), color=c, linewidth=2)

ax.set_xlabel("log₁₀(Time interval) [yr]", fontsize=12)
ax.set_ylabel("log₁₀(Erosion rate) [mm/yr]", fontsize=12)
ax.set_title("Erosion Rate vs. Observation Timescale by Methodology", fontsize=14)
ax.legend(fontsize=8, loc="best")
fig.tight_layout()
fig.savefig("output/figures/figure2_rate_vs_timescale_by_method.png", dpi=150)
plt.close(fig)
print("Figure 2 saved.")

# ── Figure 3: Boxplot of erosion rates by process ─────────────────────────
fig, ax = plt.subplots(figsize=(6, 5))
positions = [1, 2]
data = [all_ref[all_ref["process"] == "glacial"]["log_rate"],
        all_ref[all_ref["process"] == "fluvial"]["log_rate"]]
bp = ax.boxplot(data, positions=positions, widths=0.5, patch_artist=True)
bp["boxes"][0].set_facecolor(colors["glacial"])
bp["boxes"][1].set_facecolor(colors["fluvial"])
for i, proc in enumerate(["glacial", "fluvial"]):
    sub = all_ref[all_ref["process"] == proc]
    jitter = np.random.default_rng(42).uniform(-0.1, 0.1, len(sub))
    ax.scatter(np.full(len(sub), positions[i]) + jitter, sub["log_rate"],
               alpha=0.3, c=colors[proc], edgecolors="none", s=20)
ax.set_xticklabels(["Glacial", "Fluvial"], fontsize=12)
ax.set_ylabel("log₁₀(Erosion rate) [mm/yr]", fontsize=12)
ax.set_title("Erosion Rate Distribution by Process", fontsize=14)
fig.tight_layout()
fig.savefig("output/figures/figure3_rate_distribution_by_process.png", dpi=150)
plt.close(fig)
print("Figure 3 saved.")

# ── Figure 4: Validation results (formation vs holdout) ───────────────────
import json
val_results = {}
for finding in ["F1", "F2", "F3"]:
    path = f"output/evidence/{finding}/validation_result.json"
    if os.path.exists(path):
        with open(path) as fh:
            val_results[finding] = json.load(fh)

fig, ax = plt.subplots(figsize=(6, 5))
findings = []
formation_vals = []
holdout_vals = []
labels = []
for fname, data in val_results.items():
    findings.append(fname)
    holdout_vals.append(data.get("holdout_metric", 0))
    formation_vals.append(data.get("formation_value", 0))
    labels.append(fname)

x = np.arange(len(findings))
width = 0.35
ax.bar(x - width/2, formation_vals, width, label="Formation", color="#4c72b0", alpha=0.8)
ax.bar(x + width/2, holdout_vals, width, label="Holdout", color="#dd8452", alpha=0.8)
ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.5)
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=12)
ax.set_ylabel("Metric value", fontsize=12)
ax.set_title("Formation vs. Holdout Validation", fontsize=14)
ax.legend(fontsize=10)
fig.tight_layout()
fig.savefig("output/figures/figure4_validation.png", dpi=150)
plt.close(fig)
print("Figure 4 saved.")

print("All figures generated.")

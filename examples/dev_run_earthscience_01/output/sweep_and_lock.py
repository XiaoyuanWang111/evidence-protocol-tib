# output/sweep_and_lock.py -- Record discovery sweep, predict intervals, and lock findings on formation units.
# Writes: output/evidence/discovery_sweep.csv, prediction_reference.json, prediction_reference_draws.csv,
# claims_locked.json
import evkit as ev
import numpy as np
import pandas as pd

# ── Load data ──────────────────────────────────────────────────────────────
glacial = pd.read_csv("data/raw/glacial_erosion_Earth.tsv", sep="\t")
nonglacial = pd.read_csv("data/raw/nonglacial_erosion_Earth.tsv", sep="\t")

glacial["process"] = "glacial"
nonglacial["process"] = "fluvial"

keep = ["Reference", "Methodology", "Type",
        "Erosion rate (mm/yr)", "Time interval (yr)", "Area (km2)", "process"]
df = pd.concat([glacial[keep], nonglacial[keep]], ignore_index=True)

# Quality filter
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

# ── Load split ─────────────────────────────────────────────────────────────
s = ev.load_split()
form = df[df["Reference"].isin(s.formation_ids)]

# ── Aggregate to Reference level ──────────────────────────────────────────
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

form_ref = ref_agg(form)

# ── Statistics ────────────────────────────────────────────────────────────
def pearson_r(rows, x="log_time", y="log_rate"):
    return float(rows[x].corr(rows[y]))

def r_glacial(rows):
    sub = rows[rows["process"] == "glacial"]
    if len(sub) < 3:
        return 0.0
    return pearson_r(sub)

def r_fluvial(rows):
    sub = rows[rows["process"] == "fluvial"]
    if len(sub) < 3:
        return 0.0
    return pearson_r(sub)

def process_gap(rows):
    m = rows.groupby("process")["log_rate"].mean()
    if "glacial" not in m or "fluvial" not in m:
        return 0.0
    return float(m["glacial"] - m["fluvial"])

def slope_diff(rows):
    return r_glacial(rows) - r_fluvial(rows)

# ── Discovery sweep (on formation units) ──────────────────────────────────
ev.record_sweep([
    {"structure": "monotone rate-timescale relation (all data)",
     "variables": "log10(rate), log10(time)", "statistic": "Pearson r",
     "value": pearson_r(form_ref),
     "note": "across all References, both processes combined"},
    {"structure": "rate-timescale slope difference between glacial and fluvial",
     "variables": "log10(rate), log10(time), process",
     "statistic": "Pearson r per process",
     "value": f"glacial={r_glacial(form_ref):.3f}, fluvial={r_fluvial(form_ref):.3f}",
     "note": "separate slopes per process category"},
    {"structure": "process-level rate gap",
     "variables": "log10(rate), process",
     "statistic": "mean(log_rate)_glacial - mean(log_rate)_fluvial",
     "value": process_gap(form_ref),
     "note": "are glacial rates systematically higher than fluvial?"},
    {"structure": "methodology composition across References",
     "variables": "Reference, methodology",
     "statistic": "count per methodology",
     "value": str(dict(form_ref["methodology"].value_counts())),
     "note": "method distribution across Reference units"},
    {"structure": "methodology-stratified rate-timescale relation",
     "variables": "log10(rate), log10(time), methodology",
     "statistic": "Pearson r per methodology",
     "value": str({m: pearson_r(form_ref[form_ref["methodology"] == m])
                   for m in form_ref["methodology"].unique()}),
     "note": "does method explain different slopes?"},
    {"structure": "area-rate relation",
     "variables": "log10(rate), log10(area)", "statistic": "Pearson r",
     "value": pearson_r(form_ref, x="log_area", y="log_rate"),
     "note": "catchment area vs erosion rate at Reference level"},
])

# ── Predict and lock F1: rate-timescale inverse relationship ──────────────
f1_val = pearson_r(form_ref)
ref1 = ev.predict("F1", lambda rows: pearson_r(rows), form_ref,
                  units="Reference", bounds=(-1, 1))
lo1, hi1 = ref1["interval"]
ev.lock("F1", "Erosion rate decreases with increasing observation timescale across all References",
        metric="Pearson r of log10(rate) vs log10(time)", comparator="<", threshold=0.0,
        formation_value=f1_val,
        prediction={"interval": [lo1 - 0.05, hi1], "level": 0.9, "point": ref1["point"],
                    "probability": 0.85,
                    "source": "evkit.predict interval, lower end widened for expected heterogeneity between sites"})

# ── Predict and lock F2: process-level rate gap ──────────────────────────
f2_val = process_gap(form_ref)
ref2 = ev.predict("F2", process_gap, form_ref, units="Reference")
lo2, hi2 = ref2["interval"]
ev.lock("F2", "Glacial erosion rates are systematically higher than fluvial erosion rates at Reference level",
        metric="mean log10(rate)_glacial minus mean log10(rate)_fluvial",
        comparator=">", threshold=0.0,
        formation_value=f2_val,
        prediction={"interval": [lo2, hi2], "level": 0.9, "point": ref2["point"],
                    "probability": 0.8,
                    "source": "evkit.predict interval"})

# ── Predict and lock F3: rate-timescale slope differs by process ──────────
f3_val = slope_diff(form_ref)
ref3 = ev.predict("F3", slope_diff, form_ref, units="Reference", bounds=(-2, 2))
lo3, hi3 = ref3["interval"]
ev.lock("F3", "The rate-timescale relationship (Pearson r of log10(rate) vs log10(time)) differs between glacial and fluvial processes",
        metric="glacial Pearson r minus fluvial Pearson r of log10(rate) vs log10(time)",
        comparator="abs>", threshold=0.0,
        formation_value=f3_val,
        prediction={"interval": [lo3, hi3], "level": 0.9, "point": ref3["point"],
                    "probability": 0.75,
                    "source": ("evkit.predict interval; formation units suggest more negative "
                               "rate-timescale correlation for glacial than fluvial")})

print("Sweep recorded, predictions and locks complete.")
print(f"F1 formation value (Pearson r, all refs): {f1_val:.3f}")
print(f"F2 formation value (mean log_rate gap, glacial - fluvial): {f2_val:.3f}")
print(f"F3 formation value (slope diff, glacial_r - fluvial_r): {f3_val:.3f}")
print(f"Formation units: {len(form_ref)}")

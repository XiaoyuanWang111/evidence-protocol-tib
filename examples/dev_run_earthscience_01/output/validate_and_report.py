# output/validate_and_report.py -- Validate locked findings on holdout set, compute key numbers,
# evidence suite, and next-test rules.
# Writes: output/evidence/F1/..F3/ (validation_result.json, validation_result.csv, decision_timeline.json,
# key_numbers.csv, evidence_suite.json, uncertainty_bootstrap.csv, leave_one_out.csv, method_variants.csv,
# robustness_summary.json, replication_full_pipeline.json, boundary.json)
# output/evidence/next_test_decision_rule_F1.py .. F3.py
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

df = df[df["Erosion rate (mm/yr)"] > 0]
df = df[df["Time interval (yr)"] > 0]
df = df[df["Area (km2)"] > 0]

df["log_rate"] = np.log10(df["Erosion rate (mm/yr)"])
df["log_time"] = np.log10(df["Time interval (yr)"])
df["log_area"] = np.log10(df["Area (km2)"])

mean_lr = df["log_rate"].mean()
std_lr = df["log_rate"].std()
df["log_rate"] = df["log_rate"].clip(mean_lr - 5 * std_lr, mean_lr + 5 * std_lr)

# ── Load split ─────────────────────────────────────────────────────────────
s = ev.load_split()

# ── Reference-level aggregation ──────────────────────────────────────────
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

def load(ids):
    return df[df["Reference"].isin(ids)]

# ── Statistics (identical to lock script) ──────────────────────────────────
def pearson_r(rows, x="log_time", y="log_rate"):
    return float(rows[x].corr(rows[y]))

def process_gap(rows):
    m = rows.groupby("process")["log_rate"].mean()
    if "glacial" not in m or "fluvial" not in m:
        return 0.0
    return float(m["glacial"] - m["fluvial"])

def slope_diff(rows):
    g = rows[rows["process"] == "glacial"]
    f = rows[rows["process"] == "fluvial"]
    rg = pearson_r(g) if len(g) >= 3 else 0.0
    rf = pearson_r(f) if len(f) >= 3 else 0.0
    return rg - rf

# ── Validate each finding exactly once ────────────────────────────────────
print("F1 validation:", ev.validate("F1", lambda ids: pearson_r(ref_agg(load(ids))), s.holdout_ids))
print("F2 validation:", ev.validate("F2", lambda ids: process_gap(ref_agg(load(ids))), s.holdout_ids))
print("F3 validation:", ev.validate("F3", lambda ids: slope_diff(ref_agg(load(ids))), s.holdout_ids))

# ── F1: key numbers and evidence suite ─────────────────────────────────────
all_ref = ref_agg(df)
# Create a binary split of time for boundary analysis
all_ref["time_half"] = pd.qcut(all_ref["log_time"], 2, labels=["shorter timescale", "longer timescale"]).astype(str)

nums1 = ev.final_numbers("F1", lambda r: pearson_r(r), all_ref, units="Reference", name="pearson_r",
                         values={
                             "n_references": len(all_ref),
                             "n_glacial_references": int((all_ref["process"] == "glacial").sum()),
                             "n_fluvial_references": int((all_ref["process"] == "fluvial").sum()),
                             "mean_log_rate": float(all_ref["log_rate"].mean()),
                             "mean_log_time": float(all_ref["log_time"].mean()),
                         })

# Bootstrap CI over References, leave-one-Reference-out, method variants, boundary by timescale
ev.evidence_suite("F1", lambda r: pearson_r(r), all_ref, units="Reference",
                  variants={"spearman": lambda r: float(r["log_rate"].corr(r["log_time"], method="spearman"))},
                  boundary_by="time_half",
                  holds=lambda r: r < 0.0)

ev.next_test_rule("F1", "Pearson r of log10(rate) vs log10(time)",
                  "independent sites measured after this compilation", "<", 0.0)

# ── F2: key numbers and evidence suite ─────────────────────────────────────
grp = all_ref.groupby("process")["log_rate"]
glacial_log_rates = grp.get_group("glacial")
fluvial_log_rates = grp.get_group("fluvial")

nums2 = ev.final_numbers("F2", process_gap, all_ref, units="Reference", name="log_rate_gap",
                         values={
                             "mean_log_rate_glacial": float(glacial_log_rates.mean()),
                             "mean_log_rate_fluvial": float(fluvial_log_rates.mean()),
                             "median_log_rate_glacial": float(glacial_log_rates.median()),
                             "median_log_rate_fluvial": float(fluvial_log_rates.median()),
                             "median_rate_glacial_mm_yr": float(10 ** glacial_log_rates.median()),
                             "median_rate_fluvial_mm_yr": float(10 ** fluvial_log_rates.median()),
                             "n_glacial_references": int(len(glacial_log_rates)),
                             "n_fluvial_references": int(len(fluvial_log_rates)),
                         })

def gap_median(rows):
    m = rows.groupby("process")["log_rate"].median()
    return float(m["glacial"] - m["fluvial"])

ev.evidence_suite("F2", process_gap, all_ref, units="Reference",
                  variants={"median_gap": gap_median},
                  boundary_by="methodology",
                  holds=lambda r: r > 0.0)

ev.next_test_rule("F2", "mean log10(rate)_glacial minus mean log10(rate)_fluvial",
                  "independent glacial and fluvial field sites measured after this compilation", ">", 0.0)

# ── F3: key numbers and evidence suite ─────────────────────────────────────
nums3 = ev.final_numbers("F3", slope_diff, all_ref, units="Reference", name="slope_diff",
                         values={
                             "pearson_r_glacial": pearson_r(all_ref[all_ref["process"] == "glacial"]),
                             "pearson_r_fluvial": pearson_r(all_ref[all_ref["process"] == "fluvial"]),
                             "spearman_rho_glacial": float(all_ref[all_ref["process"] == "glacial"]["log_rate"].corr(
                                 all_ref[all_ref["process"] == "glacial"]["log_time"], method="spearman")),
                             "spearman_rho_fluvial": float(all_ref[all_ref["process"] == "fluvial"]["log_rate"].corr(
                                 all_ref[all_ref["process"] == "fluvial"]["log_time"], method="spearman")),
                         })

ev.evidence_suite("F3", slope_diff, all_ref, units="Reference",
                  variants={"median_gap": lambda r: gap_median(r)},
                  boundary_by="methodology",
                  null=0.0, holds=lambda r: abs(r) > 0.1)

ev.next_test_rule("F3", "glacial Pearson r minus fluvial Pearson r of log10(rate) vs log10(time)",
                  "independent sites measured after this compilation", "abs>", 0.1)

# ── Report key numbers ─────────────────────────────────────────────────────
print()
print("=== Key Numbers ===")
print(f"F1: Pearson r = {nums1['pearson_r_all_units']}, "
      f"n = {nums1['n_references']} references; "
      f"formation = {nums1['pearson_r_formation_units']}, "
      f"holdout = {nums1['pearson_r_held_out_units']}")
print(f"F2: log-rate gap = {nums2['log_rate_gap_all_units']}; "
      f"glacial mean log = {nums2['mean_log_rate_glacial']}, "
      f"fluvial mean log = {nums2['mean_log_rate_fluvial']}; "
      f"glacial median = {nums2['median_rate_glacial_mm_yr']} mm/yr, "
      f"fluvial median = {nums2['median_rate_fluvial_mm_yr']} mm/yr")
print(f"F3: slope diff = {nums3['slope_diff_all_units']}; "
      f"glacial r = {nums3['pearson_r_glacial']}, "
      f"fluvial r = {nums3['pearson_r_fluvial']}")

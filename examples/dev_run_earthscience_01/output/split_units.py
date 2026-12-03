# output/split_units.py -- records a data split by Reference (paper), stratified by Type (glacial/nonglacial)
# Only loads unit identifiers; no statistics of outcomes or relationships are computed.
import csv
import evkit as ev

# Load only unit identifiers from both main data files
glacial = list(csv.DictReader(open("data/raw/glacial_erosion_Earth.tsv"), delimiter="\t"))
nonglacial = list(csv.DictReader(open("data/raw/nonglacial_erosion_Earth.tsv"), delimiter="\t"))

# Assign each row a unit: Reference (the published paper)
# and a stratum: "glacial" vs "nonglacial"
all_units = []
for row in glacial:
    ref = row["Reference"].strip()
    all_units.append((ref, "glacial"))
for row in nonglacial:
    ref = row["Reference"].strip()
    all_units.append((ref, "nonglacial"))

# Deduplicate: each Reference appears once, with strata = which dataset(s) it belongs to
from collections import OrderedDict
units_map = OrderedDict()
for ref, stratum in all_units:
    if ref not in units_map:
        units_map[ref] = {"glacial": False, "nonglacial": False}
    units_map[ref][stratum] = True

# Determine stratum for each unit: "both" if it appears in both datasets, else the one it's in
unit_ids = []
strata = {}
n_glacial_only = 0
n_nonglacial_only = 0
n_both = 0
for ref, membership in units_map.items():
    unit_ids.append(ref)
    if membership["glacial"] and membership["nonglacial"]:
        strata[ref] = "both"
        n_both += 1
    elif membership["glacial"]:
        strata[ref] = "glacial"
        n_glacial_only += 1
    else:
        strata[ref] = "nonglacial"
        n_nonglacial_only += 1

print(f"Total unique references (units): {len(unit_ids)}")
print(f"  Glacial-only: {n_glacial_only}")
print(f"  Nonglacial-only: {n_nonglacial_only}")
print(f"  Both datasets: {n_both}")

# Record the split: ~30% holdout, stratified by Type so both process categories appear in both sides
s = ev.split(
    unit_ids,
    holdout_fraction=0.3,
    seed=0,
    unit_description="Reference (published paper): rows from the same paper are not fully independent replicates",
    strata=strata,
)

print(f"\nSplit recorded:")
print(f"  Formation units: {len(s.formation_ids)}")
print(f"  Holdout units: {len(s.holdout_ids)}")

# Show stratum balance
for stratum_name in ("glacial", "nonglacial", "both"):
    f_count = sum(1 for u in s.formation_ids if strata[u] == stratum_name)
    h_count = sum(1 for u in s.holdout_ids if strata[u] == stratum_name)
    total = f_count + h_count
    if total > 0:
        print(f"  {stratum_name}: {f_count} formation, {h_count} holdout"
              f" ({h_count/(total or 1):.0%} held out)")

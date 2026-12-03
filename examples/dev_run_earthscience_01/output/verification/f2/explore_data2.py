
import pandas as pd
import numpy as np
import os

WORKSPACE = "/path/to/runs/final/EarthScience_01_glacial_fluvial_erosion/s0/workspace"

glacial = pd.read_csv(os.path.join(WORKSPACE, "data/raw/glacial_erosion_Earth.tsv"), sep="\t")
nonglacial = pd.read_csv(os.path.join(WORKSPACE, "data/raw/nonglacial_erosion_Earth.tsv"), sep="\t")

print("=== Glacial data ===")
print(f"Rows: {len(glacial)}")
print(f"Columns: {list(glacial.columns)}")
print(f"Unique References: {glacial['Reference'].nunique()}")
print(f"Methodology distribution:\n{glacial['Methodology'].value_counts()}")
print(f"Type distribution:\n{glacial['Type'].value_counts()}")

print("\n=== Nonglacial data ===")
print(f"Rows: {len(nonglacial)}")
print(f"Unique References: {nonglacial['Reference'].nunique()}")
print(f"Methodology distribution:\n{nonglacial['Methodology'].value_counts()}")
print(f"Type distribution:\n{nonglacial['Type'].value_counts()}")

# Check overlap
glacial_refs = set(glacial['Reference'].str.strip())
nonglacial_refs = set(nonglacial['Reference'].str.strip())
both = glacial_refs & nonglacial_refs
print(f"\nReferences in both datasets: {len(both)}")
if len(both) > 0:
    print(list(both)[:10])

# Erosion rate stats
print("\n=== Erosion rate stats ===")
for name, data in [("Glacial", glacial), ("Nonglacial", nonglacial)]:
    rates = data['Erosion rate (mm/yr)']
    rates_pos = rates[rates > 0]
    print(f"{name}: {len(rates_pos)} positive rates, median={rates_pos.median():.4f}, mean={rates_pos.mean():.4f}")

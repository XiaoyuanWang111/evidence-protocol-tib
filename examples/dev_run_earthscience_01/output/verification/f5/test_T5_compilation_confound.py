
import pandas as pd
import numpy as np
from scipy import stats
import os

workspace = "/path/to/runs/final/EarthScience_01_glacial_fluvial_erosion/s0/workspace"

glacial = pd.read_csv(os.path.join(workspace, "data/raw/glacial_erosion_Earth.tsv"), sep="\t")
nonglacial = pd.read_csv(os.path.join(workspace, "data/raw/nonglacial_erosion_Earth.tsv"), sep="\t")
glacial["process"] = "glacial"
nonglacial["process"] = "fluvial"

# Check: are precipitation and slope values from the same source for glacial vs fluvial?
# The glacial data has "This study" as the main compilation (294/427 rows)
# The nonglacial data has OCTOPUS, Chen et al., GloRiSe as main compilations

# Let's look at the precipitation and slope data sources
print("=== Data source analysis ===")
print()

# For glacial "This study" - where do precip and slope come from?
glacial_this = glacial[glacial["Compilation"] == "This study"]
print(f"Glacial 'This study': {len(glacial_this)} rows")
print(f"  Precip missing: {glacial_this['Precipitation (mm/yr)'].isna().sum()}")
print(f"  Slope missing: {glacial_this['Slope (m/km)'].isna().sum()}")

# Check the prior compilations for precipitation data
print("\n=== Prior compilation precipitation files ===")
precip_files = [
    "data/raw/prior compilations/CHELSEA/precipitation_glacial.tsv",
    "data/raw/prior compilations/CHELSEA/precipitation_nonglacial.tsv"
]
for f in precip_files:
    path = os.path.join(workspace, f)
    if os.path.exists(path):
        df = pd.read_csv(path, sep="\t")
        print(f"{f}: {len(df)} rows, columns={list(df.columns)}")

# Check slope files
print("\n=== Slope files ===")
slope_files = [
    "data/raw/slope_glacial.tsv",
    "data/raw/slope_nonglacial.tsv"
]
for f in slope_files:
    path = os.path.join(workspace, f)
    if os.path.exists(path):
        df = pd.read_csv(path, sep="\t")
        print(f"{f}: {len(df)} rows, columns={list(df.columns)}")

# Let's look at the actual precipitation values more carefully
print("\n=== Precipitation distribution ===")
glacial_precip = glacial["Precipitation (mm/yr)"].dropna()
nonglacial_precip = nonglacial["Precipitation (mm/yr)"].dropna()
print(f"Glacial precip: mean={glacial_precip.mean():.1f}, median={glacial_precip.median():.1f}, std={glacial_precip.std():.1f}")
print(f"Nonglacial precip: mean={nonglacial_precip.mean():.1f}, median={nonglacial_precip.median():.1f}, std={nonglacial_precip.std():.1f}")

print("\n=== Slope distribution ===")
glacial_slope = glacial["Slope (m/km)"].dropna()
nonglacial_slope = nonglacial["Slope (m/km)"].dropna()
print(f"Glacial slope: mean={glacial_slope.mean():.1f}, median={glacial_slope.median():.1f}, std={glacial_slope.std():.1f}")
print(f"Nonglacial slope: mean={nonglacial_slope.mean():.1f}, median={nonglacial_slope.median():.1f}, std={nonglacial_slope.std():.1f}")

# Check if the precipitation values look like they come from a global grid
# (e.g., rounded to certain values, limited range)
print("\n=== Unique precipitation values (first 30) ===")
print("Glacial:", sorted(glacial_precip.unique())[:30])
print("Nonglacial:", sorted(nonglacial_precip.unique())[:30])

# Check the CHELSEA precipitation data
print("\n=== CHELSEA glacial precipitation ===")
chelsea_g_path = os.path.join(workspace, "data/raw/prior compilations/CHELSEA/precipitation_glacial.tsv")
chelsea_g = pd.read_csv(chelsea_g_path, sep="\t")
print(f"Columns: {list(chelsea_g.columns)}")
print(chelsea_g.head())
print(f"\nUnique precip values: {sorted(chelsea_g.iloc[:, 1].unique())[:20]}")

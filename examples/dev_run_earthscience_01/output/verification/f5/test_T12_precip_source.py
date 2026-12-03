
import pandas as pd
import numpy as np
import os

workspace = "/path/to/runs/final/EarthScience_01_glacial_fluvial_erosion/s0/workspace"

# Check the CHELSEA precipitation data
print("=== CHELSEA precipitation data ===")
chelsea_g = pd.read_csv(os.path.join(workspace, "data/raw/prior compilations/CHELSEA/precipitation_glacial.tsv"), sep="\t")
chelsea_ng = pd.read_csv(os.path.join(workspace, "data/raw/prior compilations/CHELSEA/precipitation_nonglacial.tsv"), sep="\t")

print(f"Glacial: {chelsea_g.shape}")
print(f"  Columns: {list(chelsea_g.columns)}")
print(f"  First 5 rows:")
print(chelsea_g.head())
print(f"\nNonglacial: {chelsea_ng.shape}")
print(f"  Columns: {list(chelsea_ng.columns)}")
print(f"  First 5 rows:")
print(chelsea_ng.head())

# The CHELSEA data seems to have Longitude in the Precipitation column
# Let me check the actual column names
print("\n=== CHELSEA file structure ===")
with open(os.path.join(workspace, "data/raw/prior compilations/CHELSEA/precipitation_glacial.tsv"), "r") as f:
    print("First line:", f.readline())
    print("Second line:", f.readline())

# Check the CHELSEA code
print("\n=== CHELSEA code ===")
with open(os.path.join(workspace, "data/raw/prior compilations/CHELSEA/annualprecipitation.jl"), "r") as f:
    print(f.read()[:2000])

# Check the references
print("\n=== CHELSEA references ===")
with open(os.path.join(workspace, "data/raw/prior compilations/CHELSEA/references.txt"), "r") as f:
    print(f.read()[:1000])

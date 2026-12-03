
import numpy as np
import pandas as pd
import os

WORKSPACE = os.environ.get("WORKSPACE", "/path/to/runs/final/EarthScience_01_glacial_fluvial_erosion/s0/workspace")

glacial = pd.read_csv(os.path.join(WORKSPACE, "data/raw/glacial_erosion_Earth.tsv"), sep="\t")
nonglacial = pd.read_csv(os.path.join(WORKSPACE, "data/raw/nonglacial_erosion_Earth.tsv"), sep="\t")

# Check Cosmogenic surface rows in raw data
for label, d in [("glacial", glacial), ("nonglacial", nonglacial)]:
    cs = d[d["Methodology"] == "Cosmogenic surface"]
    print(f"\n{label} Cosmogenic surface rows: {len(cs)}")
    if len(cs) > 0:
        print(cs[["Reference", "Area (km2)", "Erosion rate (mm/yr)", "Time interval (yr)"]].head(20))
        print(f"  Area values: {cs['Area (km2)'].unique()}")
        print(f"  Area dtype: {cs['Area (km2)'].dtype}")

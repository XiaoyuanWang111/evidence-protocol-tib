
import numpy as np
import pandas as pd
import os

WORKSPACE = os.environ.get("WORKSPACE", "/path/to/runs/final/EarthScience_01_glacial_fluvial_erosion/s0/workspace")

glacial = pd.read_csv(os.path.join(WORKSPACE, "data/raw/glacial_erosion_Earth.tsv"), sep="\t")
nonglacial = pd.read_csv(os.path.join(WORKSPACE, "data/raw/nonglacial_erosion_Earth.tsv"), sep="\t")
glacial["process"] = "glacial"
nonglacial["process"] = "fluvial"

keep = ["Reference", "Methodology", "Erosion rate (mm/yr)", "Time interval (yr)", "Area (km2)", "process"]
df = pd.concat([glacial[keep], nonglacial[keep]], ignore_index=True)

# Check Cosmogenic surface before filtering
cs_before = df[df["Methodology"] == "Cosmogenic surface"]
print(f"Cosmogenic surface rows before filtering: {len(cs_before)}")
print(f"  With Area>0: {(cs_before['Area (km2)'] > 0).sum()}")
print(f"  With Rate>0: {(cs_before['Erosion rate (mm/yr)'] > 0).sum()}")
print(f"  With Time>0: {(cs_before['Time interval (yr)'] > 0).sum()}")
print(f"  With all three: {((cs_before['Area (km2)'] > 0) & (cs_before['Erosion rate (mm/yr)'] > 0) & (cs_before['Time interval (yr)'] > 0)).sum()}")

# After filtering
df_f = df[(df["Erosion rate (mm/yr)"] > 0) & (df["Time interval (yr)"] > 0) & (df["Area (km2)"] > 0)]
cs_after = df_f[df_f["Methodology"] == "Cosmogenic surface"]
print(f"\nCosmogenic surface rows after filtering: {len(cs_after)}")
print(f"Unique references: {cs_after['Reference'].nunique()}")
print(f"References: {cs_after['Reference'].unique()}")

# Check what happens at Reference level
def ref_agg(subset):
    rows = []
    for ref, grp in subset.groupby("Reference"):
        rows.append({
            "Reference": ref,
            "log_rate": float(np.log10(grp["Erosion rate (mm/yr)"]).median()),
            "log_area": float(np.log10(grp["Area (km2)"]).median()),
            "methodology": list(grp["Methodology"].mode())[0],
        })
    return pd.DataFrame(rows)

all_ref = ref_agg(df_f)
cs_refs = all_ref[all_ref["methodology"] == "Cosmogenic surface"]
print(f"\nCosmogenic surface references at ref level: {len(cs_refs)}")
print(cs_refs[["Reference", "log_area", "log_rate"]].to_string())

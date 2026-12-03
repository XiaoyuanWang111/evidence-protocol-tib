
import numpy as np
import pandas as pd
import os

WORKSPACE = "/path/to/runs/final/EarthScience_01_glacial_fluvial_erosion/s0/workspace"

# Load raw data
glacial = pd.read_csv(os.path.join(WORKSPACE, "data/raw/glacial_erosion_Earth.tsv"), sep="\t")
nonglacial = pd.read_csv(os.path.join(WORKSPACE, "data/raw/nonglacial_erosion_Earth.tsv"), sep="\t")

# Check: for Cosmogenic detrital rows, what are the actual values?
cosmo_g = glacial[glacial["Methodology"] == "Cosmogenic detrital"].copy()
cosmo_ng = nonglacial[nonglacial["Methodology"] == "Cosmogenic detrital"].copy()

print(f"Cosmogenic detrital in glacial: {len(cosmo_g)}")
print(f"Cosmogenic detrital in nonglacial: {len(cosmo_ng)}")

# Check columns available
print(f"\nGlacial columns: {list(glacial.columns)}")
print(f"Nonglacial columns: {list(nonglacial.columns)}")

# Check: is there a relationship between Exhumation and Time interval?
# For Cosmogenic detrital, rate = exhumation / time
# If exhumation is missing, how is rate computed?

# Let's look at a few rows in detail
print("\n=== Sample Cosmogenic detrital rows (glacial) ===")
for i, (_, row) in enumerate(cosmo_g.head(10).iterrows()):
    print(f"  Ref={row['Reference']}, Rate={row['Erosion rate (mm/yr)']}, "
          f"Time={row['Time interval (yr)']}, Exhumation={row.get('Exhumation (m)', 'N/A')}, "
          f"Type={row['Type']}")

print("\n=== Sample Cosmogenic detrital rows (nonglacial) ===")
for i, (_, row) in enumerate(cosmo_ng.head(10).iterrows()):
    print(f"  Ref={row['Reference']}, Rate={row['Erosion rate (mm/yr)']}, "
          f"Time={row['Time interval (yr)']}, Exhumation={row.get('Exhumation (m)', 'N/A')}, "
          f"Type={row['Type']}")

# Check: rate * time = exhumation (in mm)
# rate (mm/yr) * time (yr) = exhumation (mm)
cosmo_all = pd.concat([cosmo_g, cosmo_ng])
cosmo_all = cosmo_all[cosmo_all["Erosion rate (mm/yr)"] > 0]
cosmo_all = cosmo_all[cosmo_all["Time interval (yr)"] > 0]
cosmo_all["computed_exhumation_mm"] = cosmo_all["Erosion rate (mm/yr)"] * cosmo_all["Time interval (yr)"]
cosmo_all["computed_exhumation_m"] = cosmo_all["computed_exhumation_mm"] / 1000

print(f"\n=== Computed exhumation (rate * time) for Cosmogenic detrital ===")
print(f"Mean: {cosmo_all['computed_exhumation_m'].mean():.2f} m")
print(f"Median: {cosmo_all['computed_exhumation_m'].median():.2f} m")
print(f"SD: {cosmo_all['computed_exhumation_m'].std():.2f} m")
print(f"CV: {cosmo_all['computed_exhumation_m'].std() / cosmo_all['computed_exhumation_m'].mean():.2f}")
print(f"Min: {cosmo_all['computed_exhumation_m'].min():.2f} m")
print(f"Max: {cosmo_all['computed_exhumation_m'].max():.2f} m")

# Check the relationship between log(rate) and log(time) for Cosmogenic detrital
# If rate = exhumation / time, then log(rate) = log(exhumation) - log(time)
# So the slope of log(rate) vs log(time) should be -1 if exhumation is constant
# But if exhumation varies, the correlation should be less than perfect

# Let's check: what is the actual relationship?
from scipy.stats import pearsonr, linregress
log_rate = np.log10(cosmo_all["Erosion rate (mm/yr)"])
log_time = np.log10(cosmo_all["Time interval (yr)"])
r, p = pearsonr(log_rate, log_time)
slope, intercept, _, _, _ = linregress(log_time, log_rate)
print(f"\nRow-level Cosmogenic detrital: r = {r:.4f}, slope = {slope:.4f}")

# The computed exhumation varies (CV = 1.51), so why is r so close to -1?
# Let's check: log(rate) = log(exhumation) - log(time)
# var(log_rate) = var(log_exhumation) + var(log_time) - 2*cov(log_exhumation, log_time)
# If var(log_exhumation) is small relative to var(log_time), r will be close to -1

log_exhumation = np.log10(cosmo_all["computed_exhumation_mm"])
print(f"\nVariance decomposition:")
print(f"  var(log_rate) = {np.var(log_rate):.4f}")
print(f"  var(log_time) = {np.var(log_time):.4f}")
print(f"  var(log_exhumation) = {np.var(log_exhumation):.4f}")
print(f"  cov(log_exhumation, log_time) = {np.cov(log_exhumation, log_time)[0,1]:.4f}")

# The correlation between log_exhumation and log_time
r_exh_time, _ = pearsonr(log_exhumation, log_time)
print(f"  r(log_exhumation, log_time) = {r_exh_time:.4f}")

# So the near-perfect r is because var(log_exhumation) is small relative to var(log_time)
# AND log_exhumation is nearly uncorrelated with log_time
print(f"\nRatio var(log_exhumation)/var(log_time) = {np.var(log_exhumation)/np.var(log_time):.4f}")
print(f"This ratio being small means rate ≈ constant/time, giving r ≈ -1")

# Now let's check: is this a genuine geomorphic signal or a mathematical artifact?
# The key question: is the exhumation thickness truly measured independently?
# For cosmogenic nuclides, the "exhumation" is typically the depth of the sample
# below the surface, which is measured independently. But the "time interval"
# is the exposure age or integration time, which is computed from the same
# nuclide concentration measurement.

# Actually, for detrital cosmogenic nuclides, the erosion rate is computed from
# the nuclide concentration in sediment. The "time interval" is typically
# the integration time = attenuation length / erosion rate.
# So time = L / rate, which means rate * time = L (constant)!
# This is a MATHEMATICAL COUPLING, not a geomorphic signal!

print("\n\n=== CRITICAL CHECK: Is time computed from rate? ===")
print("For detrital cosmogenic nuclides:")
print("  Erosion rate ε = (P * Λ) / N  (where P=production rate, Λ=attenuation length, N=concentration)")
print("  Integration time T = Λ / ε")
print("  Therefore: ε * T = Λ (constant)")
print("  log(ε) + log(T) = log(Λ)")
print("  This gives a PERFECT correlation of r = -1 between log(rate) and log(time)!")

# Let's verify: for Cosmogenic detrital, is the implied thickness ≈ attenuation length?
# Attenuation length for cosmic rays in rock ≈ 0.6 m = 600 mm
print(f"\nMean computed exhumation (rate * time) = {cosmo_all['computed_exhumation_m'].mean():.2f} m")
print(f"Expected attenuation length ≈ 0.6 m")
print(f"Ratio: {cosmo_all['computed_exhumation_m'].mean() / 0.6:.2f}")

# This confirms: the Cosmogenic detrital data have a mathematical coupling
# where rate * time ≈ constant (the attenuation length).
# This is NOT a geomorphic Sadler effect - it's a mathematical artifact!

# Similarly for Cosmogenic surface (surface exposure dating):
# The erosion rate is computed from the nuclide concentration profile,
# and the integration time is also derived from the same measurement.
cosmo_surf = pd.concat([
    glacial[glacial["Methodology"] == "Cosmogenic surface"],
    nonglacial[nonglacial["Methodology"] == "Cosmogenic surface"]
])
cosmo_surf = cosmo_surf[cosmo_surf["Erosion rate (mm/yr)"] > 0]
cosmo_surf = cosmo_surf[cosmo_surf["Time interval (yr)"] > 0]
cosmo_surf["computed_exhumation_m"] = cosmo_surf["Erosion rate (mm/yr)"] * cosmo_surf["Time interval (yr)"] / 1000
print(f"\n=== Cosmogenic surface ===")
print(f"Mean computed exhumation = {cosmo_surf['computed_exhumation_m'].mean():.2f} m")
print(f"CV = {cosmo_surf['computed_exhumation_m'].std() / cosmo_surf['computed_exhumation_m'].mean():.2f}")

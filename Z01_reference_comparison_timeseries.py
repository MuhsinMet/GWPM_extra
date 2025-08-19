"""
Z01_reference_comparison_timeseries.py

Purpose:
- Plot time series of precipitation (P) for one grid cell across reference datasets:
  ERA5, JRA3Q, IMERG, Station
- Helps verify if datasets align well in magnitude and timing.

Output:
- Line plot saved to EXTRA_PLOTS_DIR with dataset comparison
"""

import os
import xarray as xr
import matplotlib.pyplot as plt
from settings_gwpm import OUTPUT_DIRS, ALL_INPUT_DIRS, EXTRA_PLOTS_DIR
from settings_gwpm import VARIABLES

# === Configuration ===
lat = 52.5
lon = 0.5
var_short = "Temp"
var_name = VARIABLES[var_short]
datasets = ["ERA5", "JRA3Q", "IMERG", "Station"]
colors = {
    "ERA5": "black",
    "JRA3Q": "blue",
    "IMERG": "green",
    "Station": "orange"
}

os.makedirs(EXTRA_PLOTS_DIR, exist_ok=True)

# === Load and extract time series ===
time_series = {}

for ref in datasets:
    in_path = os.path.join(OUTPUT_DIRS["reference"], ref, f"{var_short}.nc")
    if not os.path.exists(in_path):
        print(f"[WARNING] Missing: {in_path}")
        continue

    ds = xr.open_dataset(in_path)
    if var_name not in ds:
        print(f"[WARNING] {var_name} not found in {ref}")
        continue

    da = ds[var_name]
    # Nearest grid cell
    da_sel = da.sel(lat=lat, lon=lon, method="nearest")
    time_series[ref] = da_sel

# === Plotting ===
plt.figure(figsize=(12, 5))
for ref, series in time_series.items():
    plt.plot(series["time"], series.values, label=ref, color=colors.get(ref, None), alpha=0.7)

plt.title(f"Z01 - Precipitation Time Series at lat={lat}, lon={lon}")
plt.ylabel("Precipitation (mm/day)")
plt.xlabel("Date")
plt.grid(True, linestyle="--", alpha=0.4)
plt.legend()
plt.tight_layout()

# === Save ===
out_path = os.path.join(EXTRA_PLOTS_DIR, f"Z01_timeseries_{var_short}_lat{lat}_lon{lon}.png")
plt.savefig(out_path, dpi=300)
plt.close()
print(f"[SAVED] {out_path}")

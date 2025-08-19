import os
import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
from settings_gwpm import OUTPUT_DIRS, START_DATE
from utils_gwpm import get_forecast_filename

# === USER CONFIG ===
MODEL = "ECMWF_IFS_Forecast"
VARIABLE = "P"  # short name like P, Temp, etc.
REFERENCE = "ERA5"
LEAD_TIME = 1
SHOW_PLOT = True  # if True, will show sample plot

# === Paths ===
ref_path = os.path.join(OUTPUT_DIRS["reference"], REFERENCE, f"{VARIABLE}.nc")
fc_filename = get_forecast_filename(MODEL, VARIABLE, LEAD_TIME, START_DATE)
fc_path = os.path.join(OUTPUT_DIRS["forecast"], MODEL, VARIABLE, fc_filename)

print("\n=== File Check ===")
print(f"Forecast:  {fc_path}")
print(f"Reference: {ref_path}")

if not os.path.exists(fc_path):
    raise FileNotFoundError(f"Forecast file not found: {fc_path}")
if not os.path.exists(ref_path):
    raise FileNotFoundError(f"Reference file not found: {ref_path}")

fc_ds = xr.open_dataset(fc_path)
ref_ds = xr.open_dataset(ref_path)

fc_var = list(fc_ds.data_vars.keys())[0]
ref_var = list(ref_ds.data_vars.keys())[0]

fc = fc_ds[fc_var]
ref = ref_ds[ref_var]

print("\n=== Dimension Check ===")
print("Forecast dims:", fc.dims)
print("Reference dims:", ref.dims)

# === Time Alignment ===
fc_times = fc.time.values
ref_times = ref.time.values
common_times = np.intersect1d(fc_times, ref_times)
print(f"\nTime steps - Forecast: {len(fc_times)}, Reference: {len(ref_times)}, Overlap: {len(common_times)}")

# === Spatial Check ===
lat_match = np.allclose(fc.lat.values, ref.lat.values)
lon_match = np.allclose(fc.lon.values, ref.lon.values)
print(f"Latitude match: {lat_match}")
print(f"Longitude match: {lon_match}")

# === Value Stats ===
print("\n=== Value Ranges ===")
print(f"Forecast P:  min={float(fc.min().values):.2f}, max={float(fc.max().values):.2f}, mean={float(fc.mean().values):.2f}")
print(f"Reference P: min={float(ref.min().values):.2f}, max={float(ref.max().values):.2f}, mean={float(ref.mean().values):.2f}")

# === Sample time series plot ===
if SHOW_PLOT and len(common_times) > 0:
    lat0, lon0 = fc.lat.values[len(fc.lat)//2], fc.lon.values[len(fc.lon)//2]
    fc_sel = fc.sel(time=common_times, lat=lat0, lon=lon0)
    ref_sel = ref.sel(time=common_times, lat=lat0, lon=lon0)

    plt.figure(figsize=(10, 4))
    plt.plot(common_times, fc_sel, label=f"{MODEL}")
    plt.plot(common_times, ref_sel, label=f"{REFERENCE}")
    plt.title(f"Sample Timeseries at ({lat0:.1f}, {lon0:.1f})")
    plt.ylabel("Precipitation (mm/day?)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("sample_timeseries.png", dpi=300)
    print("plot saved as 'sample_timeseries.png'")


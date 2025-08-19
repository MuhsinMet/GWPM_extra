#!/usr/bin/env python3
"""
Z15_check_aifs_pnew.py

Load corrected AIFS daily precipitation files (P_new),
plot:
  (1) global-mean time series (mm/day)
  (2) time-mean global map (mm/day)
for a chosen date range.

Requires: xarray, numpy, matplotlib, cartopy
"""

import os
import re
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from datetime import datetime
from settings_gwpm import BASE_OUTPUT_DIR

# --- CONFIG ---
CORRECTED_ROOT = "/mnt/datawaha/hyex/puthiyma/DATA/DATA_PROCESSED/ECMWF_AIFS_open_ensemble_forecasts/P_new"
ENS = "001"                 # ensemble member folder name
VAR_NAME = "precipitation"  # Z14 writes this name with units 'mm/day'
SAVE_DIR = os.path.join(BASE_OUTPUT_DIR, "Z15_aifs_pnew_check")
os.makedirs(SAVE_DIR, exist_ok=True)

# Select date window (inclusive). Use None to include all.
START_DATE = "2025-03-01"
END_DATE   = "2025-08-31"

# --- Helpers ---
def doy_to_datetime(doy_str: str) -> np.datetime64:
    """
    Convert 'YYYYDDD' string to numpy datetime64 (UTC midnight).
    """
    year = int(doy_str[:4])
    ddd  = int(doy_str[4:])
    dt = datetime(year, 1, 1) + np.timedelta64(ddd - 1, "D")
    # convert to pure datetime via python arithmetic:
    dt = datetime(year, 1, 1) + (dt - np.datetime64(f"{year}-01-01")).astype("timedelta64[D]").astype('timedelta64[ns]')
    return np.datetime64(dt, "ns")

def find_daily_files(root):
    """
    Return a sorted list of (path, time_from_filename) for all Daily files.
    Expected pattern: .../<init>_00/<ens>/Daily/YYYYDDD.nc
    """
    paths = []
    for init_dir in sorted(os.listdir(root)):
        if not re.match(r"\d{8}_00", init_dir):
            continue
        daily_dir = os.path.join(root, init_dir, ENS, "Daily")
        if not os.path.isdir(daily_dir):
            continue
        for fname in sorted(os.listdir(daily_dir)):
            if re.match(r"\d{7}\.nc$", fname):
                doy = fname.split(".")[0]
                t = doy_to_datetime(doy)
                paths.append((os.path.join(daily_dir, fname), t))
    # sort by time, then path for stability
    paths.sort(key=lambda x: (x[1], x[0]))
    return paths

def load_stack(paths_times, start=None, end=None):
    """
    Load single-time daily files into one DataArray:
      dims: time, lat, lon ; name: 'precipitation' ; units: 'mm/day'
    """
    das = []
    times = []
    for p, t in paths_times:
        if start and t < np.datetime64(start):
            continue
        if end and t > np.datetime64(end):
            continue
        ds = xr.open_dataset(p)
        if VAR_NAME not in ds:
            # try best-effort guess
            vkey = [k for k in ds.data_vars if ds[k].ndim >= 2][-1]
            da = ds[vkey]
            da.name = VAR_NAME
        else:
            da = ds[VAR_NAME]
        # ensure time dimension
        if "time" not in da.dims:
            da = da.expand_dims(time=[t])
        else:
            # override with filename time for safety
            da = da.isel(time=0).expand_dims(time=[t])
        das.append(da)
        times.append(t)
    if not das:
        raise RuntimeError("No files matched the date range.")
    stacked = xr.concat(das, dim="time").sortby("time")
    # standardize longitude name if needed
    if "longitude" in stacked.dims and "lon" not in stacked.dims:
        stacked = stacked.rename({"longitude": "lon"})
    if "latitude" in stacked.dims and "lat" not in stacked.dims:
        stacked = stacked.rename({"latitude": "lat"})
    stacked.attrs["units"] = "mm/day"
    return stacked

# --- Main ---
paths_times = find_daily_files(CORRECTED_ROOT)
print(f"[INFO] found {len(paths_times)} daily files under P_new")

da = load_stack(paths_times, START_DATE, END_DATE)  # (time, lat, lon)
print(f"[INFO] loaded window: {str(da.time.values[0])[:10]} → {str(da.time.values[-1])[:10]}")
print(f"[INFO] units: {da.attrs.get('units','unknown')}  shape={tuple(da.shape)}")

# Global-mean time series (area-unweighted; acceptable for quick QC)
ts = da.mean(dim=("lat", "lon"), skipna=True)

# Time-mean map
mmap = da.mean(dim="time", skipna=True)

# --- Plot ---
fig = plt.figure(figsize=(14, 5))

# Left: time series
ax1 = fig.add_subplot(1, 2, 1)
ax1.plot(ts["time"].values, ts.values, lw=1.5)
ax1.set_title(f"Global mean P (mm/day)\n{str(da.time.values[0])[:10]} → {str(da.time.values[-1])[:10]}")
ax1.set_ylabel("mm/day")
ax1.grid(True, alpha=0.3)

# Right: time-mean map
ax2 = fig.add_subplot(1, 2, 2, projection=ccrs.PlateCarree())
pc = mmap.plot(
    ax=ax2,
    transform=ccrs.PlateCarree(),
    cmap="viridis",
    robust=True,
    add_colorbar=True,
    cbar_kwargs={"label": "mm/day"}
)
ax2.set_title("Time-mean P (mm/day)")
ax2.coastlines()
ax2.add_feature(cfeature.BORDERS, linewidth=0.3)

plt.tight_layout()
out_png = os.path.join(SAVE_DIR, f"Z15_AIFS_Pnew_{str(da.time.values[0])[:10]}_{str(da.time.values[-1])[:10]}.png")
plt.savefig(out_png, dpi=200)
plt.close()
print(f"[SAVED] {out_png}")

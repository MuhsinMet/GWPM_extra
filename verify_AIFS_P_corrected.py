#!/usr/bin/env python3
"""
verify_AIFS_P_corrected.py

Verify the corrected AIFS Daily precipitation files by plotting:
  1) Time series of global area-weighted mean precipitation (mm/day)
  2) Global map of time-mean precipitation (mm/day)

INPUT (READ-ONLY):
  /mnt/datawaha/hyex/puthiyma/DATA/DATA_PROCESSED/ECMWF_AIFS_open_ensemble_forecasts/P_corrected/<cycle>/001/Daily/YYYYJJJ.nc

OUTPUTS (WRITE):
  /mnt/datawaha/hyex/puthiyma/OUTPUT/AIFS_P_corrected_verification/
    - timeseries_global_mean.csv
    - timeseries_global_mean.png
    - mean_map_P_mm_per_day.nc
    - mean_map_P_mm_per_day.png

"""

import os
import re
import sys
from glob import glob
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None  # graceful fallback

# -----------------------------
# 1) Paths & Date Window
# -----------------------------
IN_ROOT  = "/mnt/datawaha/hyex/puthiyma/DATA/DATA_PROCESSED/ECMWF_AIFS_open_ensemble_forecasts/P_corrected/"
OUT_DIR  = "/mnt/datawaha/hyex/puthiyma/OUTPUT/AIFS_P_corrected_verification"
os.makedirs(OUT_DIR, exist_ok=True)

# Optional date limits via CLI
START_DATE = None
END_DATE   = None
if len(sys.argv) >= 2:
    START_DATE = datetime.strptime(sys.argv[1], "%Y-%m-%d").date()
if len(sys.argv) >= 3:
    END_DATE = datetime.strptime(sys.argv[2], "%Y-%m-%d").date()

def within_range(d):
    if START_DATE and d < START_DATE:
        return False
    if END_DATE and d > END_DATE:
        return False
    return True

# -----------------------------
# 2) Helpers
# -----------------------------
def parse_valid_date_from_filename(fname: str):
    """
    Filenames are YYYYJJJ.nc (e.g., 2025064.nc). Convert to calendar date.
    """
    m = re.match(r"^(\d{4})(\d{3})\.nc$", fname)
    if not m:
        return None
    year = int(m.group(1)); jday = int(m.group(2))
    return (datetime(year, 1, 1) + timedelta(days=jday - 1)).date()

def find_precip_var(ds: xr.Dataset) -> str:
    """
    Try common precipitation variable names; fall back to the only data var if just one.
    """
    if "precipitation" in ds.data_vars:
        return "precipitation"
    for v in ds.data_vars:
        name = v.lower()
        if name in ("tp", "total_precipitation"):
            return v
        if "precip" in name or name.endswith("_tp"):
            return v
    if len(ds.data_vars) == 1:
        return list(ds.data_vars)[0]
    raise ValueError(f"Could not find precipitation variable. Vars: {list(ds.data_vars)}")

def area_weights_from_lat(lat_values: np.ndarray) -> np.ndarray:
    """
    Return 1D weights proportional to cos(latitude) for area-weighted means.
    """
    rad = np.deg2rad(lat_values.astype("float64"))
    w = np.cos(rad)
    # Avoid negatives at poles due to numerical jitter
    w = np.clip(w, 0.0, None)
    return w

def weighted_global_mean(da2d: xr.DataArray, wlat_1d: np.ndarray) -> float:
    """
    Compute area-weighted mean over (lat, lon). Assumes regular lon spacing.
    """
    a = da2d.values.astype("float64")
    a = np.where(np.isfinite(a), a, np.nan)

    # Broadcast weights to 2D (lat, lon)
    w2d = wlat_1d[:, None] * np.ones((1, a.shape[1]), dtype="float64")

    # Mask weights where data is NaN
    mask = np.isfinite(a)
    w2d_eff = np.where(mask, w2d, 0.0)

    num = np.nansum(a * w2d_eff)
    den = np.sum(w2d_eff)
    if den == 0:
        return np.nan
    return float(num / den)

# -----------------------------
# 3) Collect files, group by valid date
# -----------------------------
pattern = os.path.join(IN_ROOT, "*", "001", "Daily", "*.nc")
src_files = sorted(glob(pattern))
if not src_files:
    print("No corrected files found at:", pattern)
    sys.exit(0)

by_date = {}
for src in src_files:
    fname = os.path.basename(src)
    vdate = parse_valid_date_from_filename(fname)
    if vdate is None:
        continue
    if not within_range(vdate):
        continue
    by_date.setdefault(vdate, []).append(src)

dates = sorted(by_date.keys())
if not dates:
    print("No files within selected date window.")
    sys.exit(0)

# -----------------------------
# 4) Main loop: per-date median, time series, and running sum for mean map
# -----------------------------
time_series = []  # list of dicts: {"date": date, "global_mean": value}

sum_da = None     # running sum of per-date median DA
n_days = 0
lat_vals = None
lon_vals = None
wlat = None

date_iter = tqdm(dates, desc="Dates", unit="day") if tqdm else dates
for d in date_iter:
    flist = sorted(by_date[d])
    if tqdm:
        date_iter.set_postfix_str(str(d))
    else:
        print(f"Processing date: {d} ({len(flist)} files)")

    # Read all files for this date, collect their 2D fields
    daily_list = []
    for fp in flist:
        try:
            with xr.open_dataset(fp) as ds:
                var = find_precip_var(ds)
                da = ds[var].squeeze()

                # lat/lon cached (first time)
                if lat_vals is None:
                    lat_vals = da["lat"].values if "lat" in da.coords else ds["lat"].values
                    lon_vals = da["lon"].values if "lon" in da.coords else ds["lon"].values
                    wlat = area_weights_from_lat(lat_vals)

                # Clamp tiny negatives to zero
                arr = da.values.astype("float32")
                arr = np.where(arr < 0, 0.0, arr)
                daily_list.append(xr.DataArray(arr, coords={"lat": lat_vals, "lon": lon_vals}, dims=("lat", "lon")))
        except Exception as e:
            print(f"  ERROR reading {fp}: {e}")

    if len(daily_list) == 0:
        # No usable file for this date
        continue

    # Median across base cycles for this date (robust against outliers)
    if len(daily_list) == 1:
        day_da = daily_list[0]
    else:
        stacked = xr.concat(daily_list, dim="stack")
        day_da = stacked.median(dim="stack", skipna=True)

    # Update global time series (area-weighted mean)
    gmean = weighted_global_mean(day_da, wlat)
    time_series.append({"date": d, "global_mean_mm_per_day": gmean})

    # Update running sum for time-mean map
    if sum_da is None:
        sum_da = day_da.astype("float64")
    else:
        sum_da = sum_da + day_da.astype("float64")
    n_days += 1

if n_days == 0 or sum_da is None:
    print("No days accumulated; nothing to plot.")
    sys.exit(0)

mean_map = (sum_da / float(n_days)).astype("float32")
mean_map.name = "P_mean"
mean_map.attrs["units"] = "mm/day"
mean_map.attrs["long_name"] = f"Time-mean daily precipitation over {dates[0]} to {dates[-1]}"

# -----------------------------
# 5) Save: time series CSV and plot
# -----------------------------
ts_df = pd.DataFrame(time_series).sort_values("date")
csv_path = os.path.join(OUT_DIR, "timeseries_global_mean.csv")
ts_df.to_csv(csv_path, index=False)

# Plot time series
plt.figure(figsize=(12, 4.8))
plt.plot(pd.to_datetime(ts_df["date"]), ts_df["global_mean_mm_per_day"], lw=1.6)
plt.title("AIFS P_corrected — Global area-weighted mean (mm/day)")
plt.xlabel("Date")
plt.ylabel("mm/day")
plt.grid(True, ls="--", alpha=0.4)
plt.tight_layout()
png_ts = os.path.join(OUT_DIR, "timeseries_global_mean.png")
plt.savefig(png_ts, dpi=160)
plt.close()
print("Saved:", csv_path)
print("Saved:", png_ts)

# -----------------------------
# 6) Save: mean map NetCDF and plot
# -----------------------------
nc_path = os.path.join(OUT_DIR, "mean_map_P_mm_per_day.nc")
mean_map.to_netcdf(nc_path)
print("Saved:", nc_path)

# Plot mean map (no cartopy dependency)
# Use pcolormesh with lon/lat coordinates
vmin = float(np.nanpercentile(mean_map.values, 2))
vmax = float(np.nanpercentile(mean_map.values, 98))
plt.figure(figsize=(12, 5))
# Build 2D grids for pcolormesh
lon2d, lat2d = np.meshgrid(lon_vals, lat_vals)
pm = plt.pcolormesh(lon2d, lat2d, mean_map.values, shading="auto", vmin=vmin, vmax=vmax)
plt.colorbar(pm, label="mm/day")
plt.title(f"AIFS P_corrected — Time-mean daily precipitation\n{dates[0]} to {dates[-1]} (n={n_days} days)")
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.tight_layout()
png_map = os.path.join(OUT_DIR, "mean_map_P_mm_per_day.png")
plt.savefig(png_map, dpi=160)
plt.close()
print("Saved:", png_map)

# -----------------------------
# 7) Done
# -----------------------------
print("\n=== Verification complete ===")
print(f"Dates covered      : {dates[0]} → {dates[-1]}  (n_days used = {n_days})")
print("Outputs directory  :", OUT_DIR)

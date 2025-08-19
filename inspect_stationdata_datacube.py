"""
Script: inspect_station_datacubes.py

Purpose:
- Inspect and summarize station-based datacube .nc files created for GWPM project.
- Gives detailed stats: shape, missing values, grid coverage, time span, etc.
"""

import os
import xarray as xr
import numpy as np
from datetime import datetime
import pandas as pd

# === Configuration ===
STATION_DATACUBE_DIR = "/mnt/datawaha/hyex/puthiyma/GWPM_data/station_data_/datacubes"
VARIABLES = ["P", "Temp", "RelHum", "Wind"]  # Adjust if only subset exists

print("\n===== STATION DATACUBE INSPECTION =====\n")

for var in VARIABLES:
    file_path = os.path.join(STATION_DATACUBE_DIR, f"{var}.nc")
    
    if not os.path.exists(file_path):
        print(f"[MISSING] {file_path}")
        continue

    try:
        ds = xr.open_dataset(file_path)
        data_var = list(ds.data_vars)[0]
        da = ds[data_var]
        
        print(f"\n--- {var} ---")
        print(f"File: {file_path}")
        print(f"Variable: {data_var}")
        print(f"Shape: {da.shape} (time, lat, lon)")
        print(f"Dims: {list(da.dims)}")

        # Time info
        time_values = ds.time.values
        print(f"Time span: {str(time_values[0])} to {str(time_values[-1])}")
        print(f"Total time steps: {len(time_values)}")

        # Grid info
        n_lat = len(ds.lat)
        n_lon = len(ds.lon)
        n_grid = n_lat * n_lon
        print(f"Grid size: {n_lat} lat x {n_lon} lon = {n_grid} cells")

        # Missing value stats
        valid_mask = ~np.isnan(da.values)
        total_valid = np.sum(valid_mask)
        total_points = da.size
        missing_frac = 100 * (1 - total_valid / total_points)

        print(f"Valid data points: {total_valid:,} / {total_points:,} ({100 - missing_frac:.2f}%)")
        print(f"Missing data fraction: {missing_frac:.2f}%")

        # Grid cells with zero data across all time
        valid_per_grid = np.sum(valid_mask, axis=0)
        empty_grids = np.sum(valid_per_grid == 0)
        print(f"Grid cells with no data ever: {empty_grids} / {n_grid}")

        # Time coverage summary
        valid_per_time = np.sum(valid_mask, axis=(1, 2))
        for i in range(0, len(valid_per_time), max(1, len(valid_per_time)//5)):
            t = pd.to_datetime(str(time_values[i])).strftime('%Y-%m-%d')
            print(f"  {t}: {valid_per_time[i]} valid grid points")

    except Exception as e:
        print(f"[ERROR] Could not read {file_path}: {e}")

print("\n===== INSPECTION COMPLETE =====")

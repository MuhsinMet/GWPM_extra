#!/usr/bin/env python3
"""
Z14_fix_aifs_precip_daily.py

Repair AIFS daily precipitation files by:
- grouping by init: .../P/<YYYYMMDD_00>/001/Daily/YYYYDDD.nc
- converting to mm,
- computing daily increments: day_L - day_(L-1),
- downscaling crazy magnitudes (86400 or 24) when needed,
- writing corrected daily files (one time step each) with units 'mm/day' to:
  /mnt/datawaha/hyex/puthiyma/DATA/DATA_PROCESSED/ECMWF_AIFS_open_ensemble_forecasts/P_new/...

Safe to rerun; will skip outputs that already exist unless OVERWRITE=True.
"""

import os
import re
from glob import glob
import numpy as np
import xarray as xr

# --- CONFIG ---
AIFS_ROOT = "/mnt/datawaha/hyex/beckhe/DATA_PROCESSED/ECMWF_AIFS_open_ensemble_forecasts"
VAR_FOLDER = "P"              # source var folder
ENS = "001"
SUBFOLDER = "Daily"
OUT_VAR_FOLDER = "P_new"      # destination root under AIFS_ROOT
VAR_KEYS_TRY = ["precipitation", "tp", "total_precipitation", "pr", "precip"]
Q95_HOURLY = 300.0            # mm/day-ish threshold
Q95_SECOND = 10000.0
OVERWRITE = False

# ------------ helpers ------------
def find_var_key(ds):
    for k in VAR_KEYS_TRY:
        if k in ds.variables:
            return k
    # fallback: first data var that is 3D or 2D (time,lat,lon) or (lat,lon)
    for k, v in ds.variables.items():
        if k not in ds.coords and set(v.dims) & {"lat","longitude","lon"}:
            return k
    raise KeyError("Cannot find a precipitation variable in dataset.")

def to_mm(da):
    """Convert common precip units to mm (total), leave mm as‑is."""
    units = (da.attrs.get("units","") or "").lower().strip()
    out = da
    if units in {"m", "meter", "metre", "meters", "metres"}:
        out = da * 1000.0
    elif "kg m-2" in units or "kg/m^2" in units or units == "kg m**-2":
        out = da  # 1 kg/m^2 == 1 mm of water; already 'mm' total
    # Some files lie; leave others as-is and repair by magnitude check later
    return out

def scale_if_crazy(da):
    """
    If magnitudes are unrealistic, try downscaling:
    - q95 > 10000 → divide by 86400 (per-second scaled as per-day)
    - q95 > 300   → divide by 24 (per-hour scaled as per-day)
    """
    arr = da.values
    if not np.isfinite(arr).any():
        return da
    q95 = float(np.nanpercentile(arr, 95))
    if q95 > Q95_SECOND:
        da = da / 86400.0
    elif q95 > Q95_HOURLY:
        da = da / 24.0
    return da

def build_daily_increment(da_L, da_Lm1):
    """Daily increment (mm) between consecutive valid-day fields."""
    if da_Lm1 is None:
        return da_L  # L=1: treat as day-1 total
    inc = da_L - da_Lm1
    # numerical noise: tiny negatives → 0
    inc = inc.where(np.isfinite(inc))
    inc = inc.clip(min=0)
    return inc

def save_corrected(da_inc, src_path, out_root):
    """
    Write corrected single-time file, mirroring init/ens/Daily/file under out_root/OUT_VAR_FOLDER
    """
    # Mirror the directory structure using regex on src_path
    # src like: <root>/P/<YYYYMMDD_00>/001/Daily/<YYYYDDD>.nc
    m = re.search(r"/P/(\d{8}_00)/(\d{3})/Daily/(\d{7}\.nc)$", src_path)
    if not m:
        # more permissive pattern if variations exist
        m = re.search(r"/P/(\d{8}_00)/(\d+)/Daily/([^/]+)$", src_path)
    if not m:
        raise ValueError(f"Unexpected path pattern: {src_path}")
    init_str, ens_str, fname = m.group(1), m.group(2), m.group(3)

    out_dir = os.path.join(out_root, OUT_VAR_FOLDER, init_str, ens_str, "Daily")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, fname)

    if (not OVERWRITE) and os.path.exists(out_path):
        print(f"[SKIP] exists: {out_path}")
        return

    # Ensure variable name and attrs
    da_inc.attrs["units"] = "mm/day"
    ds_out = da_inc.to_dataset(name="precipitation")

    # Basic compression
    comp = dict(zlib=True, complevel=4)
    encoding = {k: comp for k in ds_out.data_vars}
    ds_out.to_netcdf(out_path, encoding=encoding)
    print(f"[WRITE] {out_path}")

# ------------ main ------------
def main():
    src_pat = os.path.join(AIFS_ROOT, VAR_FOLDER, "*_00", ENS, SUBFOLDER, "*.nc")
    all_files = sorted(glob(src_pat))
    if not all_files:
        print(f"[ERROR] no files found under {src_pat}")
        return

    # Group by init
    def init_from(p):
        m = re.search(r"/P/(\d{8}_00)/", p)
        return m.group(1) if m else None

    by_init = {}
    for f in all_files:
        init = init_from(f)
        if init: by_init.setdefault(init, []).append(f)

    out_root = os.path.join(AIFS_ROOT)  # sibling under same root
    out_root = os.path.abspath(out_root)

    total_fixed = 0
    total_skipped = 0

    for init, flist in sorted(by_init.items()):
        flist = sorted(flist)
        print(f"\n[INIT] {init} with {len(flist)} daily files")
        prev_da_mm = None

        for i, f in enumerate(flist):
            try:
                ds = xr.open_dataset(f)
                vkey = find_var_key(ds)
                da = ds[vkey]

                # Ensure there's exactly 1 time step
                if "time" in da.dims and da.sizes.get("time", 1) == 1:
                    da = da.squeeze("time")
                # Convert to mm (total)
                da_mm = to_mm(da)

                # Build increment
                inc = build_daily_increment(da_mm, prev_da_mm)

                # If increments are absurd, try downscale
                inc = scale_if_crazy(inc)

                # After all, clip negatives and set time back if needed
                if "time" not in inc.coords and "time" in ds.coords:
                    inc = inc.expand_dims(time=ds["time"])

                save_corrected(inc, f, os.path.join(AIFS_ROOT))
                total_fixed += 1

                prev_da_mm = da_mm  # for next day
            except Exception as e:
                total_skipped += 1
                print(f"[WARN] skip {f}: {e}")

    print(f"\n===== DONE =====")
    print(f"written: {total_fixed}, skipped: {total_skipped}")
    print(f"Corrected files are under: {os.path.join(AIFS_ROOT, OUT_VAR_FOLDER)}")

if __name__ == "__main__":
    main()

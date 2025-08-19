#!/usr/bin/env python3
# ECMWF_AIFS_P_correction.py
"""
Make a corrected mirror of AIFS precipitation files (Daily + 6hourly), without
touching RAW files. We auto-detect unrealistic magnitudes and divide by 1000 only
when necessary. All other files are copied as-is to keep a complete mirror.

READS (RAW):
  /mnt/datawaha/hyex/beckhe/DATA_PROCESSED/ECMWF_AIFS_open_ensemble_forecasts/P/<cycle>/001/{Daily,6hourly}/*.nc

WRITES (CORRECTED MIRROR):
  /mnt/datawaha/hyex/puthiyma/DATA/DATA_PROCESSED/ECMWF_AIFS_open_ensemble_forecasts/P_corrected/<cycle>/001/{Daily,6hourly}/*.nc

Usage (optional date window):
  python ECMWF_AIFS_P_correction.py
  python ECMWF_AIFS_P_correction.py 2025-01-01 2025-12-31
"""

import os, re, sys, shutil
from glob import glob
from datetime import datetime, timedelta
import numpy as np
import xarray as xr
import pandas as pd

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None  # graceful fallback

# --------------------
# CONFIG
# --------------------
IN_ROOT  = "/mnt/datawaha/hyex/beckhe/DATA_PROCESSED/ECMWF_AIFS_open_ensemble_forecasts/P/"
OUT_ROOT = "/mnt/datawaha/hyex/puthiyma/DATA/DATA_PROCESSED/ECMWF_AIFS_open_ensemble_forecasts/P_corrected/"
LOG_DIR  = "/mnt/datawaha/hyex/puthiyma/DATA/DATA_PROCESSED/ECMWF_AIFS_open_ensemble_forecasts/diagnostics"
os.makedirs(OUT_ROOT, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# Decision thresholds (very conservative; we're only catching obvious ×1000 cases)
Q95_THRESH = {"Daily": 500.0, "6hourly": 500.0}      # mm per period
VMAX_THRESH = {"Daily": 10000.0, "6hourly": 10000.0} # mm per period

# Behavior flags
OVERWRITE = False           # if True, recompute and overwrite outputs
CLIP_AT_ZERO = True         # clamp tiny negatives to 0
COPY_IF_NO_FIX = True       # mirror all files; copy when no correction needed

# Optional date window via CLI
START_DATE = None
END_DATE   = None
if len(sys.argv) >= 2:
    START_DATE = datetime.strptime(sys.argv[1], "%Y-%m-%d").date()
if len(sys.argv) >= 3:
    END_DATE = datetime.strptime(sys.argv[2], "%Y-%m-%d").date()

# --------------------
# HELPERS
# --------------------
def parse_valid_from_name(fname: str):
    """
    Parse YYYYJJJ(.HH)?.nc -> (date, hour_or_None)
    """
    m = re.match(r"^(\d{4})(\d{3})(?:\.(\d{2}))?\.nc$", fname)
    if not m:
        return None, None
    year = int(m.group(1)); jday = int(m.group(2))
    hour = int(m.group(3)) if m.group(3) is not None else None
    vdate = (datetime(year, 1, 1) + timedelta(days=jday - 1)).date()
    return vdate, hour

def within_range(d):
    if START_DATE and d < START_DATE:
        return False
    if END_DATE and d > END_DATE:
        return False
    return True

def find_precip_var(ds: xr.Dataset) -> str:
    if "precipitation" in ds.data_vars:
        return "precipitation"
    for v in ds.data_vars:
        name = v.lower()
        if name in ("tp","total_precipitation"): return v
        if "precip" in name or name.endswith("_tp"): return v
    if len(ds.data_vars) == 1:
        return list(ds.data_vars)[0]
    raise ValueError(f"No precip-like variable found: {list(ds.data_vars)}")

def needs_divide_by_1000(arr: np.ndarray, freq: str):
    """
    Decide if a file is obviously ×1000 too large.
    We use q95 and vmax checks. Returns (bool_decision, q95, vmax)
    """
    a = np.asarray(arr, dtype="float64").ravel()
    a = a[np.isfinite(a)]
    if a.size == 0:
        return False, np.nan, np.nan
    q95 = float(np.percentile(a, 95))
    vmax = float(np.nanmax(a))
    decision = (q95 > Q95_THRESH[freq]) or (vmax > VMAX_THRESH[freq])
    return decision, q95, vmax

def make_out_path(src_path: str) -> str:
    """
    Map: .../P/<cycle>/001/{Daily|6hourly}/filename.nc
    to:  OUT_ROOT/<cycle>/001/{Daily|6hourly}/filename.nc
    """
    if "/P/" not in src_path:
        raise ValueError(f"Unexpected path (no '/P/'): {src_path}")
    sub = src_path.split("/P/", 1)[1]  # "<cycle>/001/Daily/..."
    return os.path.join(OUT_ROOT, sub)

def freq_from_path(p: str) -> str:
    # returns "Daily" or "6hourly"
    if "/Daily/" in p:
        return "Daily"
    if "/6hourly/" in p:
        return "6hourly"
    raise ValueError(f"Unknown frequency in path: {p}")

# --------------------
# COLLECT FILES & GROUP BY DATE
# --------------------
patterns = [
    os.path.join(IN_ROOT, "*", "001", "Daily", "*.nc"),
    os.path.join(IN_ROOT, "*", "001", "6hourly", "*.nc"),
]
src_files = []
for pat in patterns:
    src_files.extend(glob(pat))
src_files = sorted(src_files)

if not src_files:
    print("No input files found.")
    sys.exit(0)

by_date = {}
for src in src_files:
    fname = os.path.basename(src)
    vdate, hour = parse_valid_from_name(fname)
    if vdate is None:
        continue
    if not within_range(vdate):
        continue
    by_date.setdefault(vdate, []).append(src)

dates = sorted(by_date.keys())
if not dates:
    print("No files within selected date window.")
    sys.exit(0)

# --------------------
# MAIN LOOP (with status)
# --------------------
log_rows = []
n_total = n_fixed = n_copied = n_skipped = n_errors = 0

date_iter = tqdm(dates, desc="Dates", unit="day") if tqdm else dates
for d in date_iter:
    files = sorted(by_date[d])
    if tqdm:
        date_iter.set_postfix_str(str(d))
        file_iter = tqdm(files, desc=f"{d}", leave=False, unit="file")
    else:
        print(f"\nProcessing date: {d}  ({len(files)} files)")
        file_iter = files

    for src in file_iter:
        n_total += 1
        out_path = make_out_path(src)
        out_dir = os.path.dirname(out_path)
        os.makedirs(out_dir, exist_ok=True)

        if (not OVERWRITE) and os.path.exists(out_path):
            n_skipped += 1
            # parse basics for log, even if skipped
            fname = os.path.basename(src)
            vdate, hour = parse_valid_from_name(fname)
            log_rows.append(dict(
                path_in=src, path_out=out_path, date=str(vdate), hour=hour,
                freq=freq_from_path(src), q95=np.nan, vmax=np.nan,
                decision="skip_exists", status="ok", error=""
            ))
            continue

        try:
            with xr.open_dataset(src) as ds:
                var = find_precip_var(ds)
                vals = ds[var].values
                f = freq_from_path(src)

                decision, q95, vmax = needs_divide_by_1000(vals, f)

                if decision:
                    # divide by 1000, clamp, set attrs and write
                    fixed = ds[var] / 1000.0
                    if CLIP_AT_ZERO:
                        fixed = xr.where(fixed < 0, 0.0, fixed)
                    fixed = fixed.astype("float32")

                    ds[var] = fixed
                    ds[var].attrs["units"] = "mm/d" if f == "Daily" else "mm/6h"
                    ds[var].attrs["long_name"] = ds[var].attrs.get(
                        "long_name", "total precipitation (corrected)"
                    )
                    for k in ("scale_factor", "add_offset"):
                        if k in ds[var].encoding:
                            ds[var].encoding.pop(k, None)
                    hist = ds.attrs.get("history", "")
                    ds.attrs["history"] = (hist + " | " if hist else "") + \
                        f"Corrected: divided precipitation by 1000; negatives clipped to 0."

                    ds.to_netcdf(out_path)
                    n_fixed += 1
                    status = "fixed_div1e3"

                else:
                    if COPY_IF_NO_FIX:
                        shutil.copy2(src, out_path)
                        n_copied += 1
                        status = "copied"
                    else:
                        n_skipped += 1
                        status = "skipped_copy_off"

                fname = os.path.basename(src)
                vdate, hour = parse_valid_from_name(fname)
                log_rows.append(dict(
                    path_in=src, path_out=out_path, date=str(vdate), hour=hour,
                    freq=f, q95=q95, vmax=vmax, decision=("divide" if decision else "copy"),
                    status=status, error=""
                ))

        except Exception as e:
            n_errors += 1
            fname = os.path.basename(src)
            vdate, hour = parse_valid_from_name(fname)
            log_rows.append(dict(
                path_in=src, path_out=out_path, date=str(vdate), hour=hour,
                freq=freq_from_path(src) if ("/Daily/" in src or "/6hourly/" in src) else "",
                q95=np.nan, vmax=np.nan, decision="error", status="error", error=str(e)
            ))
            if not tqdm:
                print(f"ERROR on {src}: {e}")
            else:
                file_iter.set_postfix_str("ERROR")

# --------------------
# SAVE LOG + SUMMARY
# --------------------
log_df = pd.DataFrame(log_rows)
log_csv = os.path.join(LOG_DIR, "P_correction_log.csv")
# Append if exists to keep history
if os.path.exists(log_csv):
    prev = pd.read_csv(log_csv)
    log_df = pd.concat([prev, log_df], ignore_index=True)
log_df.to_csv(log_csv, index=False)

print("\n=== ECMWF_AIFS_P_correction (auto-detect) summary ===")
print("Date window        :", f"{dates[0]} → {dates[-1]}")
print("Total input files  :", n_total)
print("Fixed (÷1000)      :", n_fixed)
print("Copied (no fix)    :", n_copied)
print("Skipped (exists)   :", n_skipped)
print("Errors             :", n_errors)
print("Output root        :", OUT_ROOT)
print("Log CSV            :", log_csv)

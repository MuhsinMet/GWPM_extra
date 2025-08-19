"""
Z06_forecast_P_maps_by_date.py

Purpose:
- For a given valid date and lead time, plot 4-panel global maps of precipitation
  for the forecast models: ECMWF_IFS_Forecast, ECMWF_AIFS_Forecast, GEFS, ICON.
- Uses a common color scale across panels (robust 2–98%).
- Reads forecast datacubes produced by B01 (time = valid/forecast date).

Output:
- BASE_OUTPUT_DIR/Z06_forecast_P_maps/Z06_P_maps_YYYYMMDD_leadXX.png
"""

import os
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature

from settings_gwpm import (
    OUTPUT_DIRS, VARIABLES, MODEL_COLORS, START_DATE, BASE_OUTPUT_DIR
)
from utils_gwpm import get_forecast_filename

# ====== User config ======
TARGET_DATE = "2024-09-10"   # valid date to plot (must exist in the file's time)
LEAD_TIME   = 5              # integer lead (days) corresponding to the datacube you want
MODELS = ["ECMWF_IFS_Forecast", "ECMWF_AIFS_Forecast", "GEFS", "ICON"]

# Output dir
SAVE_DIR = os.path.join(BASE_OUTPUT_DIR, "Z06_forecast_P_maps")
os.makedirs(SAVE_DIR, exist_ok=True)

var_short = "P"
var_name = VARIABLES[var_short]

# ====== Load each model's map for the date ======
maps = []
labels = []
units_hint = None

for model in MODELS:
    fname = get_forecast_filename(model, var_short, LEAD_TIME, START_DATE)
    fpath = os.path.join(OUTPUT_DIRS["forecast"], model, var_short, fname)

    if not os.path.exists(fpath):
        print(f"[WARN] Missing file for {model}: {fpath}")
        continue

    try:
        ds = xr.open_dataset(fpath)
        if var_name not in ds:
            print(f"[WARN] {model}: variable '{var_name}' not in {fpath}. Found: {list(ds.data_vars)}")
            continue

        da = ds[var_name]
        # Select the requested valid date
        if "time" not in da.coords:
            print(f"[WARN] {model}: no 'time' coordinate in datacube.")
            continue

        # Exact match preferred; fallback to nearest
        if np.datetime64(TARGET_DATE) in da.time.values:
            da_sel = da.sel(time=TARGET_DATE)
        else:
            print(f"[INFO] {model}: date {TARGET_DATE} not exact, using nearest available.")
            da_sel = da.sel(time=TARGET_DATE, method="nearest")

        # Keep units for labeling if available (prefer the first non-empty)
        u = da.attrs.get("units")
        if (units_hint is None) and u:
            units_hint = u

        maps.append(da_sel)
        labels.append(model)

    except Exception as e:
        print(f"[ERROR] Failed reading {model}: {e}")

if not maps:
    raise SystemExit("[STOP] No maps loaded. Check files, variables, or TARGET_DATE/LEAD_TIME.")

# ====== Common color scale (robust) ======
# Concatenate flattened data, ignoring NaNs
stacked = np.concatenate([m.values.ravel() for m in maps])
stacked = stacked[np.isfinite(stacked)]
if stacked.size == 0:
    raise SystemExit("[STOP] All maps are NaN at the requested date.")

vmin = np.percentile(stacked, 2)
vmax = np.percentile(stacked, 98)
if vmin == vmax:  # fallback if very flat
    vmin, vmax = np.nanmin(stacked), np.nanmax(stacked)

# ====== Plot 2x2 ======
fig, axes = plt.subplots(2, 2, figsize=(14, 8), subplot_kw={'projection': ccrs.PlateCarree()})
axes = axes.flatten()

im_last = None
for ax, da, label in zip(axes, maps, labels):
    ax.set_global()
    ax.coastlines()
    ax.add_feature(cfeature.BORDERS, linewidth=0.4)
    # optional land/ocean shading for readability
    ax.add_feature(cfeature.LAND, facecolor="lightgray", alpha=0.3)
    ax.add_feature(cfeature.OCEAN, facecolor="white", alpha=0.2)

    im_last = da.plot(
        ax=ax,
        transform=ccrs.PlateCarree(),
        cmap="viridis",
        vmin=vmin, vmax=vmax,
        add_colorbar=False
    )
    ax.set_title(label)

# hide any unused axes (in case some models missing)
for j in range(len(maps), len(axes)):
    axes[j].set_visible(False)

# Shared colorbar at bottom
cbar = fig.colorbar(im_last, ax=[ax for ax in axes if ax.get_visible()],
                    orientation="horizontal", fraction=0.05, pad=0.08)
cbar.set_label(f"Precipitation ({units_hint or 'mm/day'})")

fig.suptitle(f"P maps on {TARGET_DATE} (lead {LEAD_TIME} days)", fontsize=13)
plt.tight_layout(rect=[0, 0.03, 1, 0.96])

out_name = f"Z06_P_maps_{TARGET_DATE.replace('-', '')}_lead{LEAD_TIME:02d}.png"
out_path = os.path.join(SAVE_DIR, out_name)
plt.savefig(out_path, dpi=300)
plt.close()
print(f"[SAVED] {out_path}")

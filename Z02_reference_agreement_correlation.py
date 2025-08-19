"""
Z02_reference_agreement_metrics.py  (updated from Z02_reference_agreement_correlation.py)

Purpose:
- For each variable, compute gridwise agreement between two reference datasets (e.g., Station vs JRA3Q).
- Metrics supported: Pearson CORR (over time), RMSE (over time).
- Output: One PNG per variable per metric → saved to EXTRA_PLOTS_DIR.
"""

import os
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from settings_gwpm import OUTPUT_DIRS, VARIABLES, VARIABLE_LABELS, EXTRA_PLOTS_DIR

# ==== Config ====
REF1 = "Station"     # compare this...
REF2 = "JRA3Q"       # ...against this
VARIABLES_TO_CHECK = ["P", "Temp", "Wind", "RelHum"]
METRICS = ["CORR", "RMSE"]   # choose any subset: ["CORR"], ["RMSE"], or both
MIN_OVERLAP_DAYS = 30

os.makedirs(EXTRA_PLOTS_DIR, exist_ok=True)

def compute_corr(data1, data2):
    """Pearson correlation over time (per grid cell)."""
    a1 = data1 - data1.mean("time")
    a2 = data2 - data2.mean("time")
    num = (a1 * a2).mean("time")
    den = np.sqrt((a1 ** 2).mean("time") * (a2 ** 2).mean("time"))
    return num / den

def compute_rmse(data1, data2):
    """RMSE over time (per grid cell)."""
    return np.sqrt(((data1 - data2) ** 2).mean("time"))

for var_short in VARIABLES_TO_CHECK:
    var_name = VARIABLES[var_short]

    p1 = os.path.join(OUTPUT_DIRS["reference"], REF1, f"{var_short}.nc")
    p2 = os.path.join(OUTPUT_DIRS["reference"], REF2, f"{var_short}.nc")
    if not (os.path.exists(p1) and os.path.exists(p2)):
        print(f"[SKIP] Missing {var_short} for {REF1} or {REF2}")
        continue

    ds1 = xr.open_dataset(p1)[var_name]
    ds2 = xr.open_dataset(p2)[var_name]

    # Align time
    common_times = np.intersect1d(ds1.time.values, ds2.time.values)
    if len(common_times) < MIN_OVERLAP_DAYS:
        print(f"[WARN] {var_short}: only {len(common_times)} overlapping days; skipping.")
        continue
    a = ds1.sel(time=common_times)
    b = ds2.sel(time=common_times)

    # For correlation, mask zero-variance cells; for RMSE keep all finite pairs
    std_a = a.std("time")
    std_b = b.std("time")
    zero_var_mask = (std_a == 0) | (std_b == 0)
    a_corr = a.where(~zero_var_mask)
    b_corr = b.where(~zero_var_mask)

    for metric in METRICS:
        if metric == "CORR":
            m = compute_corr(a_corr, b_corr)
            cmap = "coolwarm"
            vmin, vmax = -1, 1
            cbar_label = f"Pearson R ({REF1} vs {REF2})"
        elif metric == "RMSE":
            # use finite mask
            a_rmse = a.where(np.isfinite(a) & np.isfinite(b))
            b_rmse = b.where(np.isfinite(a) & np.isfinite(b))
            m = compute_rmse(a_rmse, b_rmse)
            # robust scale to avoid outliers
            qlo = float(m.quantile(0.02).values)
            qhi = float(m.quantile(0.98).values)
            vmin, vmax = qlo, qhi
            cmap = "viridis"
            cbar_label = f"RMSE ({REF1} vs {REF2})"
        else:
            raise ValueError(f"Unsupported metric: {metric}")

        # ---- Plot ----
        fig = plt.figure(figsize=(10, 4))
        ax = plt.axes(projection=ccrs.PlateCarree())
        im = m.plot(
            ax=ax, transform=ccrs.PlateCarree(), cmap=cmap,
            vmin=vmin, vmax=vmax, add_colorbar=True,
            cbar_kwargs={"label": cbar_label}
        )
        ax.coastlines()
        ax.add_feature(cfeature.BORDERS, linewidth=0.5)
        ax.set_title(f"{VARIABLE_LABELS[var_short]} — {metric}  ({REF1} vs {REF2})")
        plt.tight_layout()

        out = os.path.join(EXTRA_PLOTS_DIR, f"Z02_{metric}_{var_short}_{REF1}_vs_{REF2}.png")
        plt.savefig(out, dpi=180)
        plt.close()
        print(f"[SAVED] {out}")

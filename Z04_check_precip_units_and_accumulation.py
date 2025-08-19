"""
Z04_check_precip_units_and_accumulation.py

Purpose:
- For precipitation (P) in reference datacubes (ERA5, JRA3Q, IMERG, Station),
  check if the stored values are DAILY totals, RATES, or CUMULATIVE amounts.
- Do this by:
  1) reading metadata (units)
  2) looking at the time-series behavior at a grid cell
  3) comparing the original series vs its first-difference
- Output: per-reference PNG + one combined PNG.

Notes:
- Uses settings_gwpm paths; no hardcoding.
- Safe to run before recomputing performance to diagnose unit/accumulation issues.
"""

import os
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt

from settings_gwpm import BASE_OUTPUT_DIR, OUTPUT_DIRS, VARIABLES

# ----------------------------
# User controls
# ----------------------------
# A location with non-zero rainfall occasionally (change as needed)
LAT = 52.5
LON = -1.5
# A period with enough days to see patterns (change as needed)
START = "2020-06-01"
END   = "2020-08-31"

REFERENCES = ["ERA5", "JRA3Q", "IMERG", "Station"]
VAR_SHORT = "P"
VAR_NAME = VARIABLES[VAR_SHORT]

# Output folder (Z04-prefixed, as you wanted)
SAVE_DIR = os.path.join(BASE_OUTPUT_DIR, "Z04_precip_unit_accum_check")
os.makedirs(SAVE_DIR, exist_ok=True)


def load_series(ref_name, var_short=VAR_SHORT, var_name=VAR_NAME):
    """Load a reference datacube and return a (time,) DataArray at nearest grid."""
    path = os.path.join(OUTPUT_DIRS["reference"], ref_name, f"{var_short}.nc")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing reference file: {path}")
    ds = xr.open_dataset(path)
    if var_name not in ds:
        raise KeyError(f"Variable '{var_name}' not found in {path}. Found: {list(ds.data_vars)}")
    da = ds[var_name].sel(lat=LAT, lon=LON, method="nearest")
    da = da.sel(time=slice(START, END))
    return da


def analyze_series(label, da):
    """
    Print diagnostics and return a dictionary with:
    - 'units': attribute if present
    - 'is_cumulative_guess': bool (heuristic)
    - 'series': original (aligned)
    - 'diff': first difference (aligned to time[1:])
    """
    # Basic metadata
    units = da.attrs.get("units", "unknown")
    npts = da.count().item()
    vmin = float(da.min().values) if npts else np.nan
    vmax = float(da.max().values) if npts else np.nan
    vmean = float(da.mean().values) if npts else np.nan

    # First difference
    diff = da.diff("time")  # same units as da but between steps
    # Stats on monotonicity & resets
    # Treat tiny negatives as zero (tolerance)
    tol = 1e-8
    valid_diff = diff.where(np.isfinite(diff))
    n_valid = int(valid_diff.count().values) if valid_diff.count() is not None else 0
    pct_non_decreasing = float(((valid_diff >= -tol).sum() / n_valid).values) if n_valid else np.nan
    pct_resets = float(((valid_diff < -tol).sum() / n_valid).values) if n_valid else np.nan

    # Heuristic: if series is mostly non-decreasing with occasional resets → likely cumulative
    # e.g., pct_non_decreasing > 0.85 and pct_resets between ~0% and 20%
    is_cumulative_guess = False
    if n_valid > 10 and pct_non_decreasing > 0.85:
        is_cumulative_guess = True

    print(f"\n[{label}]  units: {units}, points: {npts}, min/mean/max: {vmin:.3f}/{vmean:.3f}/{vmax:.3f}")
    print(f"[{label}]  diff stats → valid: {n_valid}, %non-decreasing: {pct_non_decreasing:.2f}, %resets: {pct_resets:.2f}")
    print(f"[{label}]  Guess: {'CUMULATIVE' if is_cumulative_guess else 'NOT cumulative (daily or rate?)'}")

    return {
        "units": units,
        "is_cumulative_guess": is_cumulative_guess,
        "series": da,
        "diff": diff
    }


def plot_single(label, result_dict):
    """Plot original vs differenced for one dataset."""
    series = result_dict["series"]
    diff = result_dict["diff"]

    fig, ax1 = plt.subplots(figsize=(11, 4))
    ax1.plot(series["time"].values, series.values, lw=1.2, label="Original", color="tab:blue")
    ax1.set_ylabel(f"{VAR_NAME} (as stored)", color="tab:blue")
    ax1.tick_params(axis='y', labelcolor="tab:blue")
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    if diff.size > 0:
        ax2.plot(diff["time"].values, diff.values, lw=1.0, label="First-difference", color="tab:red", alpha=0.7)
    ax2.set_ylabel("First-difference", color="tab:red")
    ax2.tick_params(axis='y', labelcolor="tab:red")

    title_bits = [f"Z04 • {label}  ({VAR_SHORT})  {str(series['time'].values[0])[:10]} → {str(series['time'].values[-1])[:10]}"]
    title_bits.append("CUMULATIVE?" if result_dict["is_cumulative_guess"] else "not cumulative?")
    if result_dict["units"] != "unknown":
        title_bits.append(f"units: {result_dict['units']}")
    plt.title(" | ".join(title_bits), fontsize=11)

    plt.tight_layout()
    out = os.path.join(SAVE_DIR, f"Z04_{label}_P_timeseries_vs_diff.png")
    plt.savefig(out, dpi=200)
    plt.close()
    print(f"[SAVED] {out}")


def plot_combined_panel(results):
    """2x2 panel: ERA5, JRA3Q, IMERG, Station — original (blue) vs diff (red)."""
    figs, axs = plt.subplots(2, 2, figsize=(14, 7))
    flat_ax = axs.flatten()
    order = ["ERA5", "JRA3Q", "IMERG", "Station"]
    for i, label in enumerate(order):
        ax = flat_ax[i]
        r = results.get(label)
        if r is None:
            ax.set_title(f"{label} (missing)")
            ax.axis("off")
            continue
        series = r["series"]
        diff = r["diff"]
        ax.plot(series["time"].values, series.values, lw=1.1, color="tab:blue", label="Original")
        if diff.size > 0:
            ax.plot(diff["time"].values, diff.values, lw=0.9, color="tab:red", alpha=0.8, label="First-difference")
        tag = "CUMULATIVE?" if r["is_cumulative_guess"] else "not cumulative?"
        u = r["units"]
        ax.set_title(f"{label} • {tag} • units: {u}", fontsize=10)
        ax.grid(True, alpha=0.3)
    handles = [
        plt.Line2D([], [], color="tab:blue", label="Original"),
        plt.Line2D([], [], color="tab:red", label="First-difference"),
    ]
    figs.legend(handles=handles, loc="lower center", ncol=2, frameon=False)
    plt.tight_layout(rect=[0, 0.05, 1, 0.98])
    out = os.path.join(SAVE_DIR, f"Z04_panel_P_timeseries_vs_diff.png")
    plt.savefig(out, dpi=220)
    plt.close()
    print(f"[SAVED] {out}")


def main():
    results = {}
    for ref in REFERENCES:
        try:
            da = load_series(ref)
            if da.size == 0:
                print(f"[WARN] {ref}: empty selection at LAT={LAT}, LON={LON} / {START}..{END}")
                continue
            res = analyze_series(ref, da)
            results[ref] = res
            plot_single(ref, res)
        except Exception as e:
            print(f"[ERROR] {ref}: {e}")

    if results:
        plot_combined_panel(results)
    else:
        print("[INFO] Nothing to plot — no results assembled.")


if __name__ == "__main__":
    main()

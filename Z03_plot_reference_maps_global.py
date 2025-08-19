import os
import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from settings_gwpm import BASE_OUTPUT_DIR

# === Configuration ===
target_date = "2020-06-15"
variables = {
    "P": "precipitation",
    "Temp": "air_temperature",
    "Wind": "wind_speed",
    "RelHum": "relative_humidity"
}
references = ["JRA3Q", "IMERG", "Station", "ERA5"]

input_base = os.path.join(BASE_OUTPUT_DIR, "reference_datacubes")
output_dir = os.path.join(BASE_OUTPUT_DIR, "extra_plots")
os.makedirs(output_dir, exist_ok=True)

def plot_variable_on_date(var_short, var_name):
    fig, axs = plt.subplots(2, 2, figsize=(14, 7), subplot_kw={'projection': ccrs.PlateCarree()})
    axs = axs.flatten()

    for i, ref in enumerate(references):
        ax = axs[i]
        file_path = os.path.join(input_base, ref, f"{var_short}.nc")
        if not os.path.exists(file_path):
            ax.set_title(f"{ref} - MISSING")
            ax.axis('off')
            continue

        try:
            ds = xr.open_dataset(file_path)
            da = ds[var_name].sel(time=target_date, method="nearest")

            da_plot = da.where(da.notnull(), 0)

            im = da_plot.plot.pcolormesh(
                ax=ax,
                transform=ccrs.PlateCarree(),
                cmap="viridis",
                add_colorbar=False,
                vmin=float(da.min()), vmax=float(da.max())
            )
            ax.set_title(f"{ref}")
            ax.coastlines()
            ax.add_feature(cfeature.BORDERS, linewidth=0.3)
            ax.add_feature(cfeature.LAND, facecolor='lightgray')
            ax.add_feature(cfeature.OCEAN, facecolor='lightblue')

        except Exception as e:
            ax.set_title(f"{ref} - ERROR")
            ax.axis('off')
            print(f"[ERROR] {ref} - {e}")

    # Colorbar and layout
    cbar_ax = fig.add_axes([0.92, 0.25, 0.015, 0.5])
    fig.colorbar(im, cax=cbar_ax, label=var_name)

    fig.suptitle(f"{var_name} on {target_date}", fontsize=14)
    fig.tight_layout(rect=[0, 0, 0.9, 0.95])

    out_path = os.path.join(output_dir, f"Z03_ref_maps_{var_short}_{target_date}.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[SAVED] {out_path}")

# === Run for all variables ===
for var_short, var_name in variables.items():
    plot_variable_on_date(var_short, var_name)

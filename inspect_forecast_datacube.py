import xarray as xr
import numpy as np

path = "/mnt/datawaha/hyex/puthiyma/GWPM_data/forecast_datacubes/GEFS/P/GEFS_P_lead05_from2024-09-01 00:00:00.nc"
ds = xr.open_dataset(path)

path_ref = "/mnt/datawaha/hyex/puthiyma/GWPM_data/reference_datacubes/ERA5/P.nc"
ref = xr.open_dataset(path_ref)
print("Reference time range:", ref.time.min().values, "to", ref.time.max().values)

print(ds)
print("Time range:", ds.time.min().values, "to", ds.time.max().values)
print("NaN count:", ds["precipitation"].isnull().sum().item())

common_time = np.intersect1d(ds.time.values, ref.time.values)
print("Common dates count:", len(common_time))

ds_sel = ds.sel(time=common_time)
ref_sel = ref.sel(time=common_time)

corr = xr.corr(ds_sel["precipitation"], ref_sel["precipitation"], dim="time")
print(corr)
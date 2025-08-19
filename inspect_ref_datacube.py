import xarray as xr

path_ref = "/mnt/datawaha/hyex/puthiyma/GWPM_data/reference_datacubes/ERA5/Temp.nc"
ref = xr.open_dataset(path_ref)
print("Reference time range:", ref.time.min().values, "to", ref.time.max().values)

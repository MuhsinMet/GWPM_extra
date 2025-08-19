import scipy.io
import os

# Replace with path to a few example station .mat files
mat_file = "/mnt/datawaha/hyex/beckhe/DATA_PROCESSED/station_data/GHCND_MXN00008290.mat"

# Load the .mat file
mat = scipy.io.loadmat(mat_file, struct_as_record=False, squeeze_me=True)

# Print all top-level keys
print("[INFO] Keys in .mat file:")
print(mat.keys())

# Try checking for common time-related keys
for key in mat:
    if "date" in key.lower() or "time" in key.lower():
        print(f"\n[INFO] Content of key '{key}':")
        print(mat[key][:10])  # show first 10 values (if array-like)

# Optional: preview shape/type of each item
print("\n[INFO] Variable types:")
for key in mat:
    print(f"{key}: type = {type(mat[key])}, shape = {getattr(mat[key], 'shape', 'NA')}")

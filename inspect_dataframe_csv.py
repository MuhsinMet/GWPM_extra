import os
import pandas as pd
import tqdm

# === Config ===
CSV_DIR = "/mnt/datawaha/hyex/puthiyma/GWPM_data/station_data/dataframe"  # Adjust if needed
VARIABLES = ["P", "Temp", "RelHum", "Wind"]

for var in VARIABLES:
    csv_path = os.path.join(CSV_DIR, f"{var}.csv")
    
    if not os.path.exists(csv_path):
        print(f"\n[INFO] {var}.csv not found. Skipping.")
        continue

    print(f"\n=== Checking {var}.csv ===")
    df = pd.read_csv(csv_path)

    total_rows = len(df)
    station_count = df['station_id'].count()
    station_unique = df['station_id'].nunique()
    date_count = df['date'].count()
    value_count = df['value'].count()
    value_non_null = (~df['value'].isna()).sum()

    print(f"Total rows           : {total_rows}")
    print(f"Station IDs          : total = {station_count}, unique = {station_unique}")
    print(f"Dates                : total = {date_count}, unique = {df['date'].nunique()}")
    print(f"Values               : total = {value_count}, non-null = {value_non_null}")
    print("Null summary:")
    print(df.isnull().sum())


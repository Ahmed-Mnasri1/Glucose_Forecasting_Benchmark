
import time

start = time.time()

import zipfile
import pandas as pd

with zipfile.ZipFile("data/raw/big_ideas_lab.zip") as z:
    with z.open("big-ideas-lab-glycemic-variability-and-wearable-device-data-1.1.3/001/Dexcom_001.csv") as f:
        df = pd.read_csv(f)

print("type:", type(df))
print("shape:", df.shape)
print("dimensions:", df.ndim)
print("\ncolumn dtypes:")
print(df.dtypes)

print("\ninfo:")
df.info()

print("\ndescribe:")
print(df.describe(include="all"))
df.to_csv("notebooks/output.csv", index=False)



## first trial , it sucks to see the data
#print(df.head(20).to_string(index=False))
#df.to_csv("notebooks/output.csv", index=False)
##
# still sucks to see the data
##from tabulate import tabulate
#print(tabulate(df.head(20), headers="keys", tablefmt="psql", showindex=False))

end = time.time()

print(f"Took {end - start:.6f} seconds")

# The file uses a different column name and includes metadata rows before the actual measurements.
timestamp_col = "Timestamp (YYYY-MM-DDThh:mm:ss)"

# Keep only the real glucose measurement rows (EGV events) and convert the timestamp column.
measurements = df[df[timestamp_col].notna() & (df["Event Type"] == "EGV")].copy()
measurements[timestamp_col] = pd.to_datetime(measurements[timestamp_col])

if not measurements.empty:
    first_ts = measurements[timestamp_col].min()
    last_ts = measurements[timestamp_col].max()
    days = (last_ts - first_ts).days

    print("First measurement:", first_ts)
    print("Last measurement:", last_ts)
    print("Number of days in measurements:", days)
else:
    print("No measurement rows were found.")
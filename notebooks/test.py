
import time

start = time.time()

import zipfile
import pandas as pd

with zipfile.ZipFile("data/raw/big-ideas-lab-glycemic-variability-and-wearable-device-data-1.1.3.zip") as z:
    with z.open("big-ideas-lab-glycemic-variability-and-wearable-device-data-1.1.3/001/Dexcom_001.csv") as f:
        df = pd.read_csv(f)

print(df.head(20).to_string(index=False))
print("Loaded rows:", len(df))

print("shape:", df.shape)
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


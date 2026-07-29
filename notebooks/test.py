
import time

start = time.time()

import zipfile
import pandas as pd

with zipfile.ZipFile("data/raw/big-ideas-lab-glycemic-variability-and-wearable-device-data-1.1.3.zip") as z:
    with z.open("big-ideas-lab-glycemic-variability-and-wearable-device-data-1.1.3/001/Dexcom_001.csv") as f:
        df = pd.read_csv(f)

print(df.head())
print(df.shape)

end = time.time()

print(f"Took {end - start:.6f} seconds")


"""Generate synthetic data.csv with 10,000 rows and a 'close' column."""
import numpy as np
import pandas as pd

np.random.seed(42)
close = np.random.uniform(50, 150, 10000)
pd.DataFrame({"close": close}).to_csv("data.csv", index=False)
print(f"Generated data.csv with {len(close)} rows")

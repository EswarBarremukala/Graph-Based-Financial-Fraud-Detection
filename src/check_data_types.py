
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "PS_20174392719_1491204439457_log.csv"
)

print("=" * 55)
print("DATA TYPE ANALYSIS")
print("=" * 55)

df = pd.read_csv(DATASET_PATH, nrows=1000)

print("\nCOLUMN DATA TYPES:\n")

for column, dtype in df.dtypes.items():
    print(f"{column}: {dtype}")

print("\nDATA TYPE ANALYSIS COMPLETED!")

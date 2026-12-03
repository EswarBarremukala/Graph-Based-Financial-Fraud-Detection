
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "PS_20174392719_1491204439457_log.csv"
)

total_rows = 0
duplicate_rows = 0

print("=" * 55)
print("DUPLICATE TRANSACTION ANALYSIS")
print("=" * 55)

for chunk in pd.read_csv(DATASET_PATH, chunksize=100000):

    total_rows += len(chunk)

    duplicate_rows += chunk.duplicated().sum()

print("\nTotal Records:", total_rows)
print("Duplicate Records:", duplicate_rows)

unique_rows = total_rows - duplicate_rows

print("Non-Duplicate Records:", unique_rows)

print("\nDuplicate analysis completed!")

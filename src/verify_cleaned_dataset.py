
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "paysim_cleaned.csv"
)

total_rows = 0
fraud_count = 0
legitimate_count = 0

print("=" * 55)
print("CLEANED DATASET VERIFICATION")
print("=" * 55)

for chunk in pd.read_csv(DATASET_PATH, chunksize=100000):

    total_rows += len(chunk)

    fraud_count += (chunk["isFraud"] == 1).sum()
    legitimate_count += (chunk["isFraud"] == 0).sum()

print("\nTotal Records:", total_rows)
print("Total Columns:", len(chunk.columns))

print("\nFraud Distribution:")
print("Fraudulent:", fraud_count)
print("Legitimate:", legitimate_count)

print("\nColumn Names:")
print(chunk.columns.tolist())

print("\nDataset Size:")
print(
    round(DATASET_PATH.stat().st_size / (1024 * 1024), 2),
    "MB"
)

print("\nDataset verification completed!")

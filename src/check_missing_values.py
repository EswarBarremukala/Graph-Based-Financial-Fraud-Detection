
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "PS_20174392719_1491204439457_log.csv"
)

missing_counts = {}
total_rows = 0

print("=" * 55)
print("MISSING VALUE ANALYSIS")
print("=" * 55)

for chunk in pd.read_csv(DATASET_PATH, chunksize=100000):

    total_rows += len(chunk)

    for column in chunk.columns:

        missing = chunk[column].isnull().sum()

        missing_counts[column] = (
            missing_counts.get(column, 0) + missing
        )

print("\nTotal Records:", total_rows)

print("\nMISSING VALUES BY COLUMN")

for column, count in missing_counts.items():

    percentage = (count / total_rows) * 100

    print(
        f"{column}: {count} missing values "
        f"({percentage:.4f}%)"
    )

print("\nTotal Missing Values:", sum(missing_counts.values()))

print("\nMissing value analysis completed!")

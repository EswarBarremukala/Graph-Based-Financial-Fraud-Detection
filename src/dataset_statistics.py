
import pandas as pd
from pathlib import Path

# Locate project directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Dataset path
DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "PS_20174392719_1491204439457_log.csv"
)

print("=" * 55)
print("PAYSIM DATASET SIZE ANALYSIS")
print("=" * 55)

if DATASET_PATH.exists():

    # Get CSV file size without loading it
    file_size_mb = DATASET_PATH.stat().st_size / (1024 * 1024)

    print("\nDataset file size:", round(file_size_mb, 2), "MB")

    # Count records using chunks
    total_rows = 0

    print("\nCounting transactions...")

    for chunk in pd.read_csv(
        DATASET_PATH,
        usecols=["step"],
        chunksize=100000
    ):
        total_rows += len(chunk)

    # Read column names separately
    columns = pd.read_csv(DATASET_PATH, nrows=0).columns

    print("\nTotal transactions:", total_rows)
    print("Total columns:", len(columns))

    print("\nColumn names:")
    for column in columns:
        print("-", column)

    print("\nDataset analysis completed!")

else:
    print("ERROR: Dataset not found!")
    print(DATASET_PATH)

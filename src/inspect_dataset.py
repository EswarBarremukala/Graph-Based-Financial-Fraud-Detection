
import pandas as pd
from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Dataset location
DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "PS_20174392719_1491204439457_log.csv"
)

print("=" * 55)
print("PAYSIM DATASET INSPECTION")
print("=" * 55)

# Check whether the dataset exists
if DATASET_PATH.exists():

    print("\nDataset found successfully!")

    # Read only the first 5 rows
    df = pd.read_csv(DATASET_PATH, nrows=5)

    print("\nDataset filename:")
    print(DATASET_PATH.name)

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nFirst 5 records:")
    print(df.to_string(index=False))

    print("\nDataset file size:")
    print(round(DATASET_PATH.stat().st_size / (1024 * 1024), 2), "MB")

else:
    print("\nERROR: Dataset file not found!")
    print("Expected location:", DATASET_PATH)

print("\nTotal columns:", len(df.columns))

print("\nFraud label column:")
print("isFraud")

print("\nSender account column:")
print("nameOrig")

print("\nReceiver account column:")
print("nameDest")
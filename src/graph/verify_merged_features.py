
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

FILE_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "transactions_with_graph_features.csv"
)

print("=" * 60)
print("MERGED DATASET VERIFICATION")
print("=" * 60)

# Read first 10 records
df = pd.read_csv(FILE_PATH, nrows=10)

print("\nFile exists:", FILE_PATH.exists())

print("\nColumns:")
print(df.columns.tolist())

print("\nTotal columns:", len(df.columns))

print("\nFirst 5 records:")
print(df.head().to_string(index=False))

print("\nMissing values in sample:")
print(df.isnull().sum())

print("\nFraud distribution in sample:")
print(df["isFraud"].value_counts())

print("\nVerification completed!")


import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

FILE_PATH = (
    PROJECT_ROOT / "data" / "processed" / "graph_features.csv"
)

print("=" * 60)
print("GRAPH FEATURE DATASET VERIFICATION")
print("=" * 60)

# Check file existence and size
print("\nFile exists:", FILE_PATH.exists())

if FILE_PATH.exists():

    file_size = FILE_PATH.stat().st_size / (1024 * 1024)

    print("File size:", round(file_size, 2), "MB")

    # Read first five records
    df = pd.read_csv(FILE_PATH, nrows=5)

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nFirst five records:")
    print(df.to_string(index=False))

    print("\nMissing values in sample:")
    print(df.isnull().sum())

    print("\nVerification completed!")

else:
    print("Graph feature file not found!")

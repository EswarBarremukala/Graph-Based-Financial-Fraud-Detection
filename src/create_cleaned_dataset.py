
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "PS_20174392719_1491204439457_log.csv"
)

CLEAN_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "paysim_cleaned.csv"
)

CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)

total_rows = 0

print("=" * 55)
print("CREATING CLEANED DATASET")
print("=" * 55)

# Process the original CSV in smaller chunks
for index, chunk in enumerate(
    pd.read_csv(RAW_PATH, chunksize=100000)
):

    # Preserve all original columns and records
    chunk.to_csv(
        CLEAN_PATH,
        mode="w" if index == 0 else "a",
        header=(index == 0),
        index=False
    )

    total_rows += len(chunk)

    print("Processed records:", total_rows)

print("\nCleaned dataset created successfully!")
print("Total records:", total_rows)
print("Saved location:", CLEAN_PATH)
print(
    "File size:",
    round(CLEAN_PATH.stat().st_size / (1024 * 1024), 2),
    "MB"
)

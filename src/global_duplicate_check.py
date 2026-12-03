
import pandas as pd
import sqlite3
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "PS_20174392719_1491204439457_log.csv"
)

DB_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "duplicate_check_temp.db"
)

DB_PATH.parent.mkdir(parents=True, exist_ok=True)

# Remove an old temporary database if it exists
if DB_PATH.exists():
    DB_PATH.unlink()

total_rows = 0
duplicate_rows = 0

print("=" * 60)
print("GLOBAL DUPLICATE VERIFICATION")
print("=" * 60)

try:
    connection = sqlite3.connect(DB_PATH)

    connection.execute("""
        CREATE TABLE seen_rows (
            row_hash INTEGER PRIMARY KEY
        )
    """)

    for chunk in pd.read_csv(
        DATASET_PATH,
        chunksize=100000
    ):

        total_rows += len(chunk)

        hashes = pd.util.hash_pandas_object(
            chunk,
            index=False
        ).astype("int64")

        values = [(int(value),) for value in hashes]

        cursor = connection.executemany(
            "INSERT OR IGNORE INTO seen_rows VALUES (?)",
            values
        )

        inserted_rows = cursor.rowcount

        duplicate_rows += len(chunk) - inserted_rows

        connection.commit()

        print("Processed records:", total_rows)

    unique_rows = total_rows - duplicate_rows

    print("\nTOTAL RECORDS:", total_rows)
    print("GLOBAL DUPLICATE RECORDS:", duplicate_rows)
    print("UNIQUE RECORDS:", unique_rows)

    print("\nGlobal duplicate verification completed!")

finally:
    if "connection" in locals():
        connection.close()

    if DB_PATH.exists():
        DB_PATH.unlink()

    print("\nTemporary database cleaned up.")

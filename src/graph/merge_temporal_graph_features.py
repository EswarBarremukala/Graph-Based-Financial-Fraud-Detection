
import pandas as pd
import numpy as np
from pathlib import Path

# Input files
TRANSACTION_FILE = Path(
    "data/processed/paysim_cleaned.csv"
)

FEATURE_FILE = Path(
    "data/processed/temporal_graph_features.csv"
)

# Output file
OUTPUT_FILE = Path(
    "data/processed/transactions_with_temporal_graph_features.csv"
)

CHUNK_SIZE = 100_000
EXPECTED_ROWS = 6_362_620

# Prevent accidental overwriting
if OUTPUT_FILE.exists():
    raise FileExistsError(
        f"{OUTPUT_FILE} already exists. "
        "Rename or move it before running this script."
    )

total_rows = 0
first_chunk = True

print("Starting chunk-wise temporal feature merge...")

transaction_reader = pd.read_csv(
    TRANSACTION_FILE,
    chunksize=CHUNK_SIZE
)

feature_reader = pd.read_csv(
    FEATURE_FILE,
    chunksize=CHUNK_SIZE
)

try:
    for chunk_number, (transactions, features) in enumerate(
        zip(transaction_reader, feature_reader),
        start=1
    ):
        # Verify matching chunk sizes
        if len(transactions) != len(features):
            raise ValueError(
                f"Chunk {chunk_number}: row count mismatch."
            )

        # Verify exact original row positions
        expected_ids = np.arange(
            total_rows,
            total_rows + len(transactions)
        )

        actual_ids = features["row_id"].to_numpy()

        if not np.array_equal(actual_ids, expected_ids):
            raise ValueError(
                f"Chunk {chunk_number}: row ID mismatch."
            )

        # Remove row_id after verification
        features = features.drop(columns=["row_id"])

        # Merge by verified row order
        merged = pd.concat(
            [
                transactions.reset_index(drop=True),
                features.reset_index(drop=True)
            ],
            axis=1
        )

        # Write output
        merged.to_csv(
            OUTPUT_FILE,
            mode="w" if first_chunk else "a",
            header=first_chunk,
            index=False
        )

        first_chunk = False
        total_rows += len(merged)

        print(
            f"Chunk {chunk_number} completed | "
            f"Rows merged: {total_rows}"
        )

finally:
    transaction_reader.close()
    feature_reader.close()

if total_rows != EXPECTED_ROWS:
    raise ValueError(
        f"Expected {EXPECTED_ROWS} rows, got {total_rows}"
    )

print("\n========== MERGE COMPLETED ==========")
print("Total transactions merged:", total_rows)
print("Expected columns: 17")
print("Output file:", OUTPUT_FILE)
print(
    "Output size (MB):",
    round(OUTPUT_FILE.stat().st_size / (1024 * 1024), 2)
)

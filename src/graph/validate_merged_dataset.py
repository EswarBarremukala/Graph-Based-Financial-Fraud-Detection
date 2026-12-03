
import pandas as pd
from pathlib import Path

FILE = Path(
    "data/processed/transactions_with_temporal_graph_features.csv"
)

EXPECTED_ROWS = 6_362_620
EXPECTED_COLUMNS = 17

graph_columns = [
    "previous_sender_transaction_count",
    "previous_receiver_transaction_count",
    "previous_sender_unique_receivers",
    "previous_receiver_unique_senders",
    "previous_sender_total_amount",
    "previous_receiver_total_amount"
]

total_rows = 0
fraud_counts = {0: 0, 1: 0}
missing_graph_values = 0
invalid_labels = 0

print("Validating merged dataset...")

reader = pd.read_csv(FILE, chunksize=100_000)

for chunk_number, chunk in enumerate(reader, start=1):

    total_rows += len(chunk)

    if len(chunk.columns) != EXPECTED_COLUMNS:
        raise ValueError("Incorrect number of columns!")

    missing_graph_values += (
        chunk[graph_columns].isna().sum().sum()
    )

    counts = chunk["isFraud"].value_counts()

    fraud_counts[0] += int(counts.get(0, 0))
    fraud_counts[1] += int(counts.get(1, 0))

    invalid_labels += int(
        (~chunk["isFraud"].isin([0, 1])).sum()
    )

    print(
        f"Validated chunk {chunk_number} | "
        f"Rows: {total_rows}"
    )

print("\n========== FINAL VALIDATION ==========")
print("Total rows:", total_rows)
print("Expected rows:", EXPECTED_ROWS)
print("Row count correct:", total_rows == EXPECTED_ROWS)
print("Number of columns:", EXPECTED_COLUMNS)
print("Missing graph feature values:", missing_graph_values)
print("Invalid fraud labels:", invalid_labels)
print("Legitimate transactions:", fraud_counts[0])
print("Fraud transactions:", fraud_counts[1])

print("\nValidation completed.")


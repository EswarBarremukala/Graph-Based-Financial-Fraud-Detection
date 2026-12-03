
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

TRANSACTION_PATH = (
    PROJECT_ROOT / "data" / "processed" / "paysim_cleaned.csv"
)

GRAPH_PATH = (
    PROJECT_ROOT / "data" / "processed" / "graph_features.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "data" / "processed" / "transactions_with_graph_features.csv"
)

CHUNK_SIZE = 100000

print("=" * 60)
print("MERGING TRANSACTION AND GRAPH FEATURES")
print("=" * 60)

# Load graph features
graph = pd.read_csv(GRAPH_PATH)

print("\nGraph feature records:", len(graph))

# Create lookup dictionaries
graph = graph.set_index("account")

sender_features = [
    "sender_transaction_count",
    "sender_unique_receivers",
    "sender_total_amount"
]

receiver_features = [
    "receiver_transaction_count",
    "receiver_unique_senders",
    "receiver_total_amount"
]

# Process transactions in chunks
first_chunk = True
total_processed = 0

for chunk_number, chunk in enumerate(
    pd.read_csv(TRANSACTION_PATH, chunksize=CHUNK_SIZE),
    start=1
):
    print(f"\nProcessing transaction chunk {chunk_number}")

    # Merge sender features
    chunk = chunk.merge(
        graph[sender_features],
        left_on="nameOrig",
        right_index=True,
        how="left"
    )

    # Merge receiver features
    chunk = chunk.merge(
        graph[receiver_features],
        left_on="nameDest",
        right_index=True,
        how="left"
    )

    # Fill missing account statistics with zero
    feature_columns = sender_features + receiver_features
    chunk[feature_columns] = chunk[feature_columns].fillna(0)

    # Append output
    chunk.to_csv(
        OUTPUT_PATH,
        mode="w" if first_chunk else "a",
        header=first_chunk,
        index=False
    )

    first_chunk = False
    total_processed += len(chunk)

    print("Chunk completed. Rows processed:", total_processed)

print("\nTotal transactions processed:", total_processed)
print("Output saved at:", OUTPUT_PATH)
print("\nGraph feature merging completed!")

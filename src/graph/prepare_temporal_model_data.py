
import pandas as pd
from pathlib import Path

INPUT_FILE = Path(
    "data/processed/transactions_with_temporal_graph_features.csv"
)

OUTPUT_DIR = Path("data/processed/model_data")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILES = {
    "train": OUTPUT_DIR / "train.csv",
    "validation": OUTPUT_DIR / "validation.csv",
    "test": OUTPUT_DIR / "test.csv"
}

for path in OUTPUT_FILES.values():
    if path.exists():
        raise FileExistsError(
            f"{path} already exists. "
            "Move or rename it before running."
        )

FEATURE_COLUMNS = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest",
    "previous_sender_transaction_count",
    "previous_receiver_transaction_count",
    "previous_sender_unique_receivers",
    "previous_receiver_unique_senders",
    "previous_sender_total_amount",
    "previous_receiver_total_amount",
    "isFraud"
]

periods = {
    "train": (1, 520),
    "validation": (521, 632),
    "test": (633, 743)
}

row_counts = {name: 0 for name in periods}
fraud_counts = {name: 0 for name in periods}

print("Preparing chronological model datasets...")

for chunk_number, chunk in enumerate(
    pd.read_csv(INPUT_FILE, chunksize=100_000),
    start=1
):
    for name, (start, end) in periods.items():

        selected = chunk[
            chunk["step"].between(start, end)
        ][FEATURE_COLUMNS]

        if selected.empty:
            continue

        output_file = OUTPUT_FILES[name]

        selected.to_csv(
            output_file,
            mode="a" if row_counts[name] > 0 else "w",
            header=row_counts[name] == 0,
            index=False
        )

        row_counts[name] += len(selected)
        fraud_counts[name] += int(
            selected["isFraud"].sum()
        )

    print(
        f"Processed chunk {chunk_number} | "
        f"Train: {row_counts['train']} | "
        f"Validation: {row_counts['validation']} | "
        f"Test: {row_counts['test']}"
    )

print("\n========== DATASET PREPARATION ==========")

for name in periods:
    print(f"\n{name.upper()}")
    print("Transactions:", row_counts[name])
    print("Fraud cases:", fraud_counts[name])
    print("File:", OUTPUT_FILES[name])

print("\nDataset preparation completed.")

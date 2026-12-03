
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "PS_20174392719_1491204439457_log.csv"
)

results = {}

for chunk in pd.read_csv(DATASET_PATH, chunksize=100000):

    # Sender balance difference
    expected_sender = (
        chunk["oldbalanceOrg"] - chunk["amount"]
    )

    sender_mismatch = (
        (expected_sender - chunk["newbalanceOrig"]).abs() > 0.01
    )

    # Receiver balance difference
    expected_receiver = (
        chunk["oldbalanceDest"] + chunk["amount"]
    )

    receiver_mismatch = (
        (expected_receiver - chunk["newbalanceDest"]).abs() > 0.01
    )

    chunk = chunk.assign(
        sender_mismatch=sender_mismatch,
        receiver_mismatch=receiver_mismatch
    )

    grouped = chunk.groupby("type").agg(
        total_transactions=("type", "size"),
        sender_mismatches=("sender_mismatch", "sum"),
        receiver_mismatches=("receiver_mismatch", "sum")
    )

    for transaction_type, row in grouped.iterrows():

        if transaction_type not in results:
            results[transaction_type] = {
                "total": 0,
                "sender": 0,
                "receiver": 0
            }

        results[transaction_type]["total"] += int(
            row["total_transactions"]
        )

        results[transaction_type]["sender"] += int(
            row["sender_mismatches"]
        )

        results[transaction_type]["receiver"] += int(
            row["receiver_mismatches"]
        )

print("=" * 65)
print("BALANCE MISMATCH ANALYSIS BY TRANSACTION TYPE")
print("=" * 65)

for transaction_type, values in results.items():

    total = values["total"]

    sender_percentage = values["sender"] / total * 100
    receiver_percentage = values["receiver"] / total * 100

    print(f"\nTransaction Type: {transaction_type}")
    print("Total Transactions:", total)

    print(
        "Sender Mismatches:",
        values["sender"],
        f"({sender_percentage:.2f}%)"
    )

    print(
        "Receiver Mismatches:",
        values["receiver"],
        f"({receiver_percentage:.2f}%)"
    )

print("\nAnalysis completed successfully!")

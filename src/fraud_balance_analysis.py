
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

for chunk in pd.read_csv(
    DATASET_PATH,
    usecols=[
        "type",
        "amount",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
        "isFraud"
    ],
    chunksize=100000
):

    # Sender mismatch
    expected_sender = (
        chunk["oldbalanceOrg"] - chunk["amount"]
    )

    sender_mismatch = (
        (expected_sender - chunk["newbalanceOrig"]).abs() > 0.01
    )

    # Receiver mismatch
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

    grouped = chunk.groupby("isFraud").agg(
        total_transactions=("isFraud", "size"),
        sender_mismatches=("sender_mismatch", "sum"),
        receiver_mismatches=("receiver_mismatch", "sum")
    )

    for label, row in grouped.iterrows():

        if label not in results:
            results[label] = {
                "total": 0,
                "sender": 0,
                "receiver": 0
            }

        results[label]["total"] += int(row["total_transactions"])
        results[label]["sender"] += int(row["sender_mismatches"])
        results[label]["receiver"] += int(row["receiver_mismatches"])

print("=" * 65)
print("FRAUD VS LEGITIMATE BALANCE ANALYSIS")
print("=" * 65)

for label, values in sorted(results.items()):

    total = values["total"]

    sender_percentage = values["sender"] / total * 100
    receiver_percentage = values["receiver"] / total * 100

    category = "FRAUDULENT" if label == 1 else "LEGITIMATE"

    print(f"\n{category} TRANSACTIONS")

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

print("\nFraud balance analysis completed!")

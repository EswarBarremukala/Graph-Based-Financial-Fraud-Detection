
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

    sender_expected = (
        chunk["oldbalanceOrg"] - chunk["amount"]
    )

    receiver_expected = (
        chunk["oldbalanceDest"] + chunk["amount"]
    )

    chunk["sender_mismatch"] = (
        (sender_expected - chunk["newbalanceOrig"]).abs() > 0.01
    )

    chunk["receiver_mismatch"] = (
        (receiver_expected - chunk["newbalanceDest"]).abs() > 0.01
    )

    grouped = chunk.groupby(["type", "isFraud"]).agg(
        total=("isFraud", "size"),
        sender_mismatches=("sender_mismatch", "sum"),
        receiver_mismatches=("receiver_mismatch", "sum")
    )

    for key, row in grouped.iterrows():

        if key not in results:
            results[key] = {
                "total": 0,
                "sender": 0,
                "receiver": 0
            }

        results[key]["total"] += int(row["total"])
        results[key]["sender"] += int(row["sender_mismatches"])
        results[key]["receiver"] += int(row["receiver_mismatches"])

print("=" * 70)
print("BALANCE MISMATCHES BY TRANSACTION TYPE AND FRAUD LABEL")
print("=" * 70)

for (transaction_type, fraud_label), values in sorted(results.items()):

    total = values["total"]

    sender_percentage = values["sender"] / total * 100
    receiver_percentage = values["receiver"] / total * 100

    category = "FRAUD" if fraud_label == 1 else "LEGITIMATE"

    print(f"\nTransaction Type: {transaction_type}")
    print("Category:", category)
    print("Total:", total)
    print(
        f"Sender Mismatches: {values['sender']} "
        f"({sender_percentage:.2f}%)"
    )
    print(
        f"Receiver Mismatches: {values['receiver']} "
        f"({receiver_percentage:.2f}%)"
    )

print("\nAnalysis completed successfully!")

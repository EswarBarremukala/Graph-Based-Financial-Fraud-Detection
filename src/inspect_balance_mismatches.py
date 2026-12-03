
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "PS_20174392719_1491204439457_log.csv"
)

columns = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud"
]

samples = {}

for chunk in pd.read_csv(
    DATASET_PATH,
    usecols=columns,
    chunksize=100000
):

    sender_expected = (
        chunk["oldbalanceOrg"] - chunk["amount"]
    )

    sender_mismatch = (
        (sender_expected - chunk["newbalanceOrig"]).abs() > 0.01
    )

    receiver_expected = (
        chunk["oldbalanceDest"] + chunk["amount"]
    )

    receiver_mismatch = (
        (receiver_expected - chunk["newbalanceDest"]).abs() > 0.01
    )

    chunk = chunk.copy()
    chunk["sender_mismatch"] = sender_mismatch
    chunk["receiver_mismatch"] = receiver_mismatch

    for transaction_type in chunk["type"].unique():

        if transaction_type not in samples:
            samples[transaction_type] = []

        selected = chunk[
            (chunk["type"] == transaction_type)
            & (
                chunk["sender_mismatch"]
                | chunk["receiver_mismatch"]
            )
        ]

        remaining = 3 - len(samples[transaction_type])

        if remaining > 0:
            samples[transaction_type].extend(
                selected.head(remaining).to_dict("records")
            )

    if all(len(records) >= 3 for records in samples.values()) and len(samples) == 5:
        break

print("=" * 70)
print("SAMPLE BALANCE MISMATCH INVESTIGATION")
print("=" * 70)

for transaction_type, records in samples.items():

    print(f"\nTRANSACTION TYPE: {transaction_type}")

    for record in records:
        print("\n", record)

print("\nInvestigation completed!")

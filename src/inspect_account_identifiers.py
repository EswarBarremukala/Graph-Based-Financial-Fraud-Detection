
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
    "type",
    "nameOrig",
    "nameDest",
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

    for transaction_type in chunk["type"].unique():

        if transaction_type not in samples:
            samples[transaction_type] = []

        remaining = 3 - len(samples[transaction_type])

        if remaining > 0:
            selected = chunk[
                chunk["type"] == transaction_type
            ]

            samples[transaction_type].extend(
                selected.head(remaining).to_dict("records")
            )

    if len(samples) == 5 and all(
        len(records) >= 3 for records in samples.values()
    ):
        break

print("=" * 65)
print("ACCOUNT IDENTIFIER ANALYSIS")
print("=" * 65)

for transaction_type, records in samples.items():

    print(f"\nTRANSACTION TYPE: {transaction_type}")

    for record in records:

        print("\nSender:", record["nameOrig"])
        print("Receiver:", record["nameDest"])
        print("Amount:", record["amount"])
        print("Fraud Label:", record["isFraud"])

print("\nAccount identifier analysis completed!")

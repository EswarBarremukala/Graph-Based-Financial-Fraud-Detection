
import pandas as pd
from pathlib import Path

# Project directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Dataset path
DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "PS_20174392719_1491204439457_log.csv"
)

# Store transaction counts
transaction_counts = {}
fraud_counts = {0: 0, 1: 0}
fraud_amount = {0: 0.0, 1: 0.0}

print("=" * 55)
print("TRANSACTION TYPE AND FRAUD ANALYSIS")
print("=" * 55)

if DATASET_PATH.exists():

    # Process dataset in chunks
    for chunk in pd.read_csv(
        DATASET_PATH,
        usecols=["type", "isFraud", "amount"],
        chunksize=100000
    ):

        # Count transaction types
        type_counts = chunk["type"].value_counts()

        for transaction_type, count in type_counts.items():
            transaction_counts[transaction_type] = (
                transaction_counts.get(transaction_type, 0) + count
            )

        # Count fraud and legitimate transactions
        labels = chunk["isFraud"].value_counts()

        for label, count in labels.items():
            fraud_counts[int(label)] += int(count)

        # Calculate amount by fraud label
        amounts = chunk.groupby("isFraud")["amount"].sum()

        for label, amount in amounts.items():
            fraud_amount[int(label)] += float(amount)

    # Display transaction types
    print("\nTRANSACTION TYPE DISTRIBUTION")

    for transaction_type, count in sorted(transaction_counts.items()):
        print(transaction_type, ":", count)

    # Display fraud distribution
    print("\nFRAUD DISTRIBUTION")

    total = sum(fraud_counts.values())

    for label in [0, 1]:
        count = fraud_counts[label]
        percentage = (count / total) * 100

        name = "Fraudulent" if label == 1 else "Legitimate"

        print(
            name,
            ":",
            count,
            "| Percentage:",
            round(percentage, 4), "%"
        )

    print("\nTRANSACTION AMOUNT BY LABEL")

    print("Legitimate amount:", round(fraud_amount[0], 2))
    print("Fraud amount:", round(fraud_amount[1], 2))

    print("\nAnalysis completed successfully!")

else:
    print("Dataset not found:", DATASET_PATH)


import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "PS_20174392719_1491204439457_log.csv"
)

invalid_counts = {
    "negative_amount": 0,
    "negative_oldbalanceOrg": 0,
    "negative_newbalanceOrig": 0,
    "negative_oldbalanceDest": 0,
    "negative_newbalanceDest": 0,
    "invalid_isFraud": 0,
    "invalid_isFlaggedFraud": 0,
    "invalid_step": 0
}

valid_types = {
    "CASH_IN",
    "CASH_OUT",
    "DEBIT",
    "PAYMENT",
    "TRANSFER"
}

invalid_types = set()

total_rows = 0

print("=" * 55)
print("INVALID VALUE ANALYSIS")
print("=" * 55)

for chunk in pd.read_csv(DATASET_PATH, chunksize=100000):

    total_rows += len(chunk)

    invalid_counts["negative_amount"] += (
        chunk["amount"] < 0
    ).sum()

    invalid_counts["negative_oldbalanceOrg"] += (
        chunk["oldbalanceOrg"] < 0
    ).sum()

    invalid_counts["negative_newbalanceOrig"] += (
        chunk["newbalanceOrig"] < 0
    ).sum()

    invalid_counts["negative_oldbalanceDest"] += (
        chunk["oldbalanceDest"] < 0
    ).sum()

    invalid_counts["negative_newbalanceDest"] += (
        chunk["newbalanceDest"] < 0
    ).sum()

    invalid_counts["invalid_isFraud"] += (
        ~chunk["isFraud"].isin([0, 1])
    ).sum()

    invalid_counts["invalid_isFlaggedFraud"] += (
        ~chunk["isFlaggedFraud"].isin([0, 1])
    ).sum()

    invalid_counts["invalid_step"] += (
        chunk["step"] <= 0
    ).sum()

    current_types = set(chunk["type"].unique())

    invalid_types.update(current_types - valid_types)

print("\nTotal Records:", total_rows)

print("\nINVALID VALUE COUNTS:")

for column, count in invalid_counts.items():
    print(f"{column}: {count}")

print("\nUnexpected Transaction Types:", invalid_types)

print("\nInvalid value analysis completed!")

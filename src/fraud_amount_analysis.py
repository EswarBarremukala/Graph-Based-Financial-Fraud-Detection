
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "PS_20174392719_1491204439457_log.csv"
)

fraud_stats = {
    "count": 0,
    "total": 0.0,
    "minimum": float("inf"),
    "maximum": float("-inf")
}

legitimate_stats = {
    "count": 0,
    "total": 0.0
}

print("=" * 55)
print("FRAUD TRANSACTION AMOUNT ANALYSIS")
print("=" * 55)

if DATASET_PATH.exists():

    for chunk in pd.read_csv(
        DATASET_PATH,
        usecols=["amount", "isFraud"],
        chunksize=100000
    ):

        fraud = chunk[chunk["isFraud"] == 1]["amount"]
        legitimate = chunk[chunk["isFraud"] == 0]["amount"]

        if not fraud.empty:

            fraud_stats["count"] += len(fraud)
            fraud_stats["total"] += fraud.sum()

            fraud_stats["minimum"] = min(
                fraud_stats["minimum"], fraud.min()
            )

            fraud_stats["maximum"] = max(
                fraud_stats["maximum"], fraud.max()
            )

        legitimate_stats["count"] += len(legitimate)
        legitimate_stats["total"] += legitimate.sum()

    print("\nFRAUDULENT TRANSACTIONS")

    print("Count:", fraud_stats["count"])
    print("Total amount:", round(fraud_stats["total"], 2))
    print("Minimum amount:", round(fraud_stats["minimum"], 2))
    print("Maximum amount:", round(fraud_stats["maximum"], 2))

    fraud_average = (
        fraud_stats["total"] / fraud_stats["count"]
    )

    print("Average amount:", round(fraud_average, 2))

    print("\nLEGITIMATE TRANSACTIONS")

    print("Count:", legitimate_stats["count"])

    legitimate_average = (
        legitimate_stats["total"] / legitimate_stats["count"]
    )

    print("Average amount:", round(legitimate_average, 2))

    print("\nAnalysis completed successfully!")

else:
    print("Dataset not found!")

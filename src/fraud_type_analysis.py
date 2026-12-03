
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "PS_20174392719_1491204439457_log.csv"
)

fraud_by_type = {}

print("=" * 55)
print("FRAUD ANALYSIS BY TRANSACTION TYPE")
print("=" * 55)

if DATASET_PATH.exists():

    for chunk in pd.read_csv(
        DATASET_PATH,
        usecols=["type", "isFraud"],
        chunksize=100000
    ):

        result = chunk.groupby(
            ["type", "isFraud"]
        ).size()

        for (transaction_type, fraud_label), count in result.items():

            key = (transaction_type, int(fraud_label))

            fraud_by_type[key] = (
                fraud_by_type.get(key, 0) + int(count)
            )

    # Convert results into a DataFrame
    records = []

    for (transaction_type, fraud_label), count in fraud_by_type.items():

        records.append({
            "Transaction_Type": transaction_type,
            "Fraud_Label": fraud_label,
            "Count": count
        })

    result_df = pd.DataFrame(records)

    # Display fraud and legitimate counts
    pivot = result_df.pivot(
        index="Transaction_Type",
        columns="Fraud_Label",
        values="Count"
    ).fillna(0)

    pivot = pivot.rename(columns={
        0: "Legitimate",
        1: "Fraudulent"
    })

    print("\nFraud distribution by transaction type:\n")
    print(pivot.to_string())

    print("\nFraud percentage within each transaction type:\n")

    if "Fraudulent" not in pivot.columns:
        pivot["Fraudulent"] = 0

    if "Legitimate" not in pivot.columns:
        pivot["Legitimate"] = 0

    pivot["Total"] = pivot["Legitimate"] + pivot["Fraudulent"]

    pivot["Fraud_Percentage"] = (
        pivot["Fraudulent"] / pivot["Total"] * 100
    )

    print(pivot[["Fraud_Percentage"]].to_string())

    print("\nAnalysis completed successfully!")

else:
    print("Dataset not found!")

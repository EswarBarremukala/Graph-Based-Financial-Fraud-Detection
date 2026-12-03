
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
        "nameDest",
        "oldbalanceDest",
        "newbalanceDest"
    ],
    chunksize=100000
):

    chunk["receiver_category"] = (
        chunk["nameDest"].str[0]
    )

    chunk["balance_unchanged"] = (
        chunk["oldbalanceDest"] == chunk["newbalanceDest"]
    )

    grouped = chunk.groupby(
        ["type", "receiver_category"]
    ).agg(
        total_transactions=("type", "size"),
        unchanged_balance=("balance_unchanged", "sum")
    )

    for key, row in grouped.iterrows():

        if key not in results:
            results[key] = {
                "total": 0,
                "unchanged": 0
            }

        results[key]["total"] += int(row["total_transactions"])
        results[key]["unchanged"] += int(row["unchanged_balance"])

print("=" * 70)
print("MERCHANT AND CUSTOMER ACCOUNT ANALYSIS")
print("=" * 70)

for (transaction_type, category), values in sorted(results.items()):

    total = values["total"]
    unchanged = values["unchanged"]

    percentage = unchanged / total * 100

    if category == "M":
        category_name = "Merchant"
    elif category == "C":
        category_name = "Customer"
    else:
        category_name = "Other"

    print(f"\nTransaction Type: {transaction_type}")
    print("Receiver Category:", category_name)
    print("Total Transactions:", total)
    print("Unchanged Receiver Balances:", unchanged)
    print(f"Unchanged Percentage: {percentage:.2f}%")

print("\nAccount type analysis completed!")

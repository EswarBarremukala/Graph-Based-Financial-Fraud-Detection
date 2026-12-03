
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "paysim_cleaned.csv"
)

REPORT_PATH = PROJECT_ROOT / "reports"

fraud_by_account = {}

for chunk in pd.read_csv(
    DATASET_PATH,
    usecols=["nameOrig", "amount", "isFraud"],
    chunksize=100000
):

    fraud_data = chunk[chunk["isFraud"] == 1]

    account_summary = fraud_data.groupby("nameOrig").agg(
        fraud_count=("amount", "count"),
        total_fraud_amount=("amount", "sum")
    )

    for account, row in account_summary.iterrows():

        if account not in fraud_by_account:
            fraud_by_account[account] = {
                "fraud_count": 0,
                "total_fraud_amount": 0.0
            }

        fraud_by_account[account]["fraud_count"] += int(
            row["fraud_count"]
        )

        fraud_by_account[account]["total_fraud_amount"] += float(
            row["total_fraud_amount"]
        )

fraud_accounts_df = pd.DataFrame.from_dict(
    fraud_by_account,
    orient="index"
)

fraud_accounts_df.index.name = "sender_account"

fraud_accounts_df = fraud_accounts_df.reset_index()

fraud_accounts_df = fraud_accounts_df.sort_values(
    by="fraud_count",
    ascending=False
)

print("=" * 60)
print("ACCOUNT-LEVEL FRAUD ANALYSIS")
print("=" * 60)

print(
    "Unique sender accounts involved in fraud:",
    len(fraud_accounts_df)
)

print(
    "Total fraudulent transactions:",
    fraud_accounts_df["fraud_count"].sum()
)

print("\nTop 10 sender accounts by fraud count:")

print(
    fraud_accounts_df.head(10).to_string(index=False)
)

REPORT_PATH.mkdir(parents=True, exist_ok=True)

output_path = REPORT_PATH / "fraud_sender_accounts.csv"

fraud_accounts_df.to_csv(output_path, index=False)

print("\nReport saved at:", output_path)
print("\nAnalysis completed successfully!")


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

fraud_by_receiver = {}

for chunk in pd.read_csv(
    DATASET_PATH,
    usecols=["nameDest", "amount", "isFraud"],
    chunksize=100000
):

    fraud_data = chunk[chunk["isFraud"] == 1]

    receiver_summary = fraud_data.groupby("nameDest").agg(
        fraud_count=("amount", "count"),
        total_fraud_amount=("amount", "sum")
    )

    for account, row in receiver_summary.iterrows():

        if account not in fraud_by_receiver:
            fraud_by_receiver[account] = {
                "fraud_count": 0,
                "total_fraud_amount": 0.0
            }

        fraud_by_receiver[account]["fraud_count"] += int(
            row["fraud_count"]
        )

        fraud_by_receiver[account]["total_fraud_amount"] += float(
            row["total_fraud_amount"]
        )

fraud_receivers_df = pd.DataFrame.from_dict(
    fraud_by_receiver,
    orient="index"
)

fraud_receivers_df.index.name = "receiver_account"

fraud_receivers_df = fraud_receivers_df.reset_index()

fraud_receivers_df = fraud_receivers_df.sort_values(
    by="fraud_count",
    ascending=False
)

print("=" * 60)
print("RECEIVER-LEVEL FRAUD ANALYSIS")
print("=" * 60)

print(
    "Unique receiver accounts involved in fraud:",
    len(fraud_receivers_df)
)

print(
    "Total fraudulent transactions:",
    fraud_receivers_df["fraud_count"].sum()
)

print("\nTop 10 receiver accounts by fraud count:")

print(
    fraud_receivers_df.head(10).to_string(index=False)
)

REPORT_PATH.mkdir(parents=True, exist_ok=True)

output_path = REPORT_PATH / "fraud_receiver_accounts.csv"

fraud_receivers_df.to_csv(output_path, index=False)

print("\nReport saved at:", output_path)
print("\nAnalysis completed successfully!")

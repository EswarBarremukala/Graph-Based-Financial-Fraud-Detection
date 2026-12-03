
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

fraud_relationships = []

for chunk in pd.read_csv(
    DATASET_PATH,
    usecols=["nameOrig", "nameDest", "amount", "isFraud"],
    chunksize=100000
):

    fraud_data = chunk[chunk["isFraud"] == 1]

    fraud_relationships.append(
        fraud_data[
            ["nameOrig", "nameDest", "amount"]
        ]
    )

relationships_df = pd.concat(
    fraud_relationships,
    ignore_index=True
)

unique_pairs = relationships_df[
    ["nameOrig", "nameDest"]
].drop_duplicates()

receiver_analysis = relationships_df.groupby(
    "nameDest"
).agg(
    fraud_transactions=("amount", "count"),
    unique_senders=("nameOrig", "nunique"),
    total_fraud_amount=("amount", "sum")
).reset_index()

receiver_analysis = receiver_analysis.sort_values(
    by=["unique_senders", "fraud_transactions"],
    ascending=False
)

print("=" * 60)
print("SENDER-RECEIVER FRAUD RELATIONSHIP ANALYSIS")
print("=" * 60)

print(
    "Total fraudulent transactions:",
    len(relationships_df)
)

print(
    "Unique sender-receiver pairs:",
    len(unique_pairs)
)

print(
    "Unique fraudulent receivers:",
    relationships_df["nameDest"].nunique()
)

print("\nTop 10 receivers by unique fraudulent senders:")

print(
    receiver_analysis.head(10).to_string(index=False)
)

REPORT_PATH.mkdir(parents=True, exist_ok=True)

output_path = REPORT_PATH / "fraud_relationships.csv"

receiver_analysis.to_csv(output_path, index=False)

print("\nReport saved at:", output_path)
print("\nAnalysis completed successfully!")

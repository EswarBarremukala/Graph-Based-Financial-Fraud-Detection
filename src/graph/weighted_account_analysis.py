
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "paysim_cleaned.csv"

print("=" * 60)
print("WEIGHTED ACCOUNT TRANSACTION ANALYSIS")
print("=" * 60)

df = pd.read_csv(DATA_PATH, nrows=1000)

# Calculate money sent by each account
sent = df.groupby("nameOrig")["amount"].sum()

# Calculate money received by each account
received = df.groupby("nameDest")["amount"].sum()

# Combine sender and receiver information
accounts = pd.DataFrame({
    "total_sent": sent,
    "total_received": received
}).fillna(0)

accounts["total_transaction_value"] = (
    accounts["total_sent"] + accounts["total_received"]
)

# Top 10 accounts by received amount
print("\nTOP 10 ACCOUNTS BY MONEY RECEIVED")
print(
    accounts.sort_values("total_received", ascending=False)
    .head(10).to_string()
)

# Top 10 accounts by sent amount
print("\nTOP 10 ACCOUNTS BY MONEY SENT")
print(
    accounts.sort_values("total_sent", ascending=False)
    .head(10).to_string()
)

# Top 10 accounts by total transaction value
print("\nTOP 10 ACCOUNTS BY TOTAL TRANSACTION VALUE")
print(
    accounts.sort_values("total_transaction_value", ascending=False)
    .head(10).to_string()
)

# Save results
output_path = PROJECT_ROOT / "reports" / "weighted_account_analysis.csv"
accounts.to_csv(output_path)

print("\nResults saved at:", output_path)
print("\nWeighted account analysis completed!")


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

fraud_count = 0
legitimate_count = 0

fraud_amount = 0.0
legitimate_amount = 0.0

fraud_by_type = {}

for chunk in pd.read_csv(
    DATASET_PATH,
    usecols=["type", "amount", "isFraud"],
    chunksize=100000
):

    fraud = chunk[chunk["isFraud"] == 1]
    legitimate = chunk[chunk["isFraud"] == 0]

    fraud_count += len(fraud)
    legitimate_count += len(legitimate)

    fraud_amount += fraud["amount"].sum()
    legitimate_amount += legitimate["amount"].sum()

    type_summary = fraud.groupby("type").size()

    for transaction_type, count in type_summary.items():
        fraud_by_type[transaction_type] = (
            fraud_by_type.get(transaction_type, 0) + count
        )

total_transactions = fraud_count + legitimate_count

fraud_percentage = (
    fraud_count / total_transactions
) * 100

legitimate_percentage = (
    legitimate_count / total_transactions
) * 100

average_fraud_amount = fraud_amount / fraud_count

average_legitimate_amount = (
    legitimate_amount / legitimate_count
)

sender_df = pd.read_csv(
    REPORT_PATH / "fraud_sender_accounts.csv"
)

receiver_df = pd.read_csv(
    REPORT_PATH / "fraud_receiver_accounts.csv"
)

relationship_df = pd.read_csv(
    REPORT_PATH / "fraud_relationships.csv"
)

summary = f"""
GRAPH-BASED FINANCIAL FRAUD DETECTION
EXPLORATORY DATA ANALYSIS SUMMARY
============================================

1. DATASET OVERVIEW

Total Transactions: {total_transactions:,}
Fraudulent Transactions: {fraud_count:,}
Legitimate Transactions: {legitimate_count:,}

Fraud Percentage: {fraud_percentage:.4f}%
Legitimate Percentage: {legitimate_percentage:.4f}%


2. FRAUD AMOUNT ANALYSIS

Average Fraud Amount: {average_fraud_amount:.2f}
Average Legitimate Amount: {average_legitimate_amount:.2f}


3. FRAUD BY TRANSACTION TYPE

"""

for transaction_type, count in sorted(fraud_by_type.items()):
    summary += f"{transaction_type}: {count:,}\n"

summary += f"""

4. ACCOUNT-LEVEL ANALYSIS

Unique Fraud Sender Accounts: {len(sender_df):,}
Unique Fraud Receiver Accounts: {len(receiver_df):,}

Maximum Fraud Transactions Per Sender:
{sender_df['fraud_count'].max()}

Maximum Fraud Transactions Per Receiver:
{receiver_df['fraud_count'].max()}


5. FRAUD RELATIONSHIP ANALYSIS

Unique Fraud Sender-Receiver Pairs:
{relationship_df["unique_senders"].sum():,}

Receivers Connected to Multiple Fraud Senders:
{(relationship_df['unique_senders'] > 1).sum():,}


6. KEY FINDINGS

- Fraud represents a very small proportion of transactions.
- Fraudulent transaction amounts have a higher average.
- Fraud is observed in CASH_OUT and TRANSFER types.
- Every fraudulent transaction has a unique sender.
- Some receiver accounts are connected to multiple fraudulent senders.
- Sender-receiver relationships may provide useful graph features.

IMPORTANT:
These are exploratory findings from a simulated dataset.
They do not independently establish real-world fraud.


END OF REPORT
"""

REPORT_PATH.mkdir(parents=True, exist_ok=True)

output_path = REPORT_PATH / "eda_summary_report.txt"

with open(output_path, "w", encoding="utf-8") as file:
    file.write(summary)

print(summary)

print("\nEDA summary saved at:", output_path)
print("\nEDA summary generation completed!")

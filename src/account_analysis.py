
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "PS_20174392719_1491204439457_log.csv"
)

# Store unique account IDs
sender_accounts = set()
receiver_accounts = set()

# Store fraudulent sender and receiver counts
fraud_senders = {}
fraud_receivers = {}

print("=" * 55)
print("ACCOUNT RELATIONSHIP ANALYSIS")
print("=" * 55)

if DATASET_PATH.exists():

    for chunk in pd.read_csv(
        DATASET_PATH,
        usecols=["nameOrig", "nameDest", "isFraud"],
        chunksize=100000
    ):

        # Collect unique sender accounts
        sender_accounts.update(chunk["nameOrig"].unique())

        # Collect unique receiver accounts
        receiver_accounts.update(chunk["nameDest"].unique())

        # Select fraudulent transactions
        fraud_chunk = chunk[chunk["isFraud"] == 1]

        # Count fraudulent sender accounts
        sender_counts = fraud_chunk["nameOrig"].value_counts()

        for account, count in sender_counts.items():
            fraud_senders[account] = (
                fraud_senders.get(account, 0) + int(count)
            )

        # Count fraudulent receiver accounts
        receiver_counts = fraud_chunk["nameDest"].value_counts()

        for account, count in receiver_counts.items():
            fraud_receivers[account] = (
                fraud_receivers.get(account, 0) + int(count)
            )

    all_accounts = sender_accounts | receiver_accounts

    print("\nACCOUNT STATISTICS")

    print("Unique sender accounts:", len(sender_accounts))
    print("Unique receiver accounts:", len(receiver_accounts))
    print("Total unique accounts:", len(all_accounts))

    print("\nFRAUD ACCOUNT STATISTICS")

    print("Unique fraud senders:", len(fraud_senders))
    print("Unique fraud receivers:", len(fraud_receivers))

    print("\nTOP 10 SENDER ACCOUNTS BY FRAUD TRANSACTIONS")

    top_senders = sorted(
        fraud_senders.items(),
        key=lambda item: item[1],
        reverse=True
    )[:10]

    for account, count in top_senders:
        print(account, ":", count)

    print("\nAnalysis completed successfully!")

else:
    print("Dataset not found!")

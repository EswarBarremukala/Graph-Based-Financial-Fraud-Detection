
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "paysim_cleaned.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "graph_features.csv"

CHUNK_SIZE = 200000

print("=" * 60)
print("GRAPH FEATURE EXTRACTION")
print("=" * 60)

# Store account-level statistics
sender_stats = {}
receiver_stats = {}

# Process dataset in chunks
for chunk_number, chunk in enumerate(
    pd.read_csv(DATA_PATH, chunksize=CHUNK_SIZE),
    start=1
):
    print(f"\nProcessing chunk {chunk_number}...")

    # Sender statistics
    sender_group = chunk.groupby("nameOrig").agg(
        sender_transaction_count=("amount", "count"),
        sender_total_amount=("amount", "sum"),
        sender_unique_receivers=("nameDest", "nunique")
    )

    for account, row in sender_group.iterrows():
        if account not in sender_stats:
            sender_stats[account] = [
                0, 0.0, set()
            ]

        sender_stats[account][0] += int(
            row["sender_transaction_count"]
        )

        sender_stats[account][1] += float(
            row["sender_total_amount"]
        )

    # Preserve unique receiver relationships across chunks
    for sender, receiver in zip(
        chunk["nameOrig"], chunk["nameDest"]
    ):
        sender_stats[sender][2].add(receiver)

    # Receiver statistics
    receiver_group = chunk.groupby("nameDest").agg(
        receiver_transaction_count=("amount", "count"),
        receiver_total_amount=("amount", "sum")
    )

    for account, row in receiver_group.iterrows():
        if account not in receiver_stats:
            receiver_stats[account] = [
                0, 0.0, set()
            ]

        receiver_stats[account][0] += int(
            row["receiver_transaction_count"]
        )

        receiver_stats[account][1] += float(
            row["receiver_total_amount"]
        )

    # Preserve unique sender relationships across chunks
    for sender, receiver in zip(
        chunk["nameOrig"], chunk["nameDest"]
    ):
        receiver_stats[receiver][2].add(sender)

    print("Chunk completed.")

print("\nCreating account feature table...")

all_accounts = set(sender_stats) | set(receiver_stats)

records = []

for account in all_accounts:
    sender = sender_stats.get(account, [0, 0.0, set()])
    receiver = receiver_stats.get(account, [0, 0.0, set()])

    records.append({
        "account": account,
        "sender_transaction_count": sender[0],
        "receiver_transaction_count": receiver[0],
        "sender_unique_receivers": len(sender[2]),
        "receiver_unique_senders": len(receiver[2]),
        "sender_total_amount": sender[1],
        "receiver_total_amount": receiver[1]
    })

features = pd.DataFrame(records)

features.to_csv(OUTPUT_PATH, index=False)

print("\nTotal accounts:", len(features))
print("Total feature columns:", len(features.columns))
print("Saved at:", OUTPUT_PATH)
print("\nGraph feature extraction completed!")

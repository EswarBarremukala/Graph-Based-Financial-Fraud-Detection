
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "PS_20174392719_1491204439457_log.csv"
)

total_rows = 0
sender_mismatch = 0
receiver_mismatch = 0

print("=" * 55)
print("BALANCE CONSISTENCY ANALYSIS")
print("=" * 55)

for chunk in pd.read_csv(DATASET_PATH, chunksize=100000):

    total_rows += len(chunk)

    # Check sender balance changes
    expected_sender_balance = (
        chunk["oldbalanceOrg"] - chunk["amount"]
    )

    sender_difference = (
        expected_sender_balance - chunk["newbalanceOrig"]
    )

    sender_mismatch += (
        sender_difference.abs() > 0.01
    ).sum()

    # Check receiver balance changes
    expected_receiver_balance = (
        chunk["oldbalanceDest"] + chunk["amount"]
    )

    receiver_difference = (
        expected_receiver_balance - chunk["newbalanceDest"]
    )

    receiver_mismatch += (
        receiver_difference.abs() > 0.01
    ).sum()

print("\nTotal Records:", total_rows)

print("\nSENDER BALANCE ANALYSIS")
print("Sender balance mismatches:", sender_mismatch)

print("\nRECEIVER BALANCE ANALYSIS")
print("Receiver balance mismatches:", receiver_mismatch)

print("\nBalance consistency analysis completed!")

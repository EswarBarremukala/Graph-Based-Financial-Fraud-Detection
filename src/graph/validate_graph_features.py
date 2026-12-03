
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

FILE_PATH = PROJECT_ROOT / "data" / "processed" / "graph_features.csv"

CHUNK_SIZE = 200000

print("=" * 60)
print("FULL GRAPH FEATURE VALIDATION")
print("=" * 60)

total_rows = 0
sender_count = 0
receiver_count = 0
sender_amount = 0.0
receiver_amount = 0.0
missing_values = 0

for chunk_number, chunk in enumerate(
    pd.read_csv(FILE_PATH, chunksize=CHUNK_SIZE),
    start=1
):
    total_rows += len(chunk)

    sender_count += chunk["sender_transaction_count"].sum()
    receiver_count += chunk["receiver_transaction_count"].sum()

    sender_amount += chunk["sender_total_amount"].sum()
    receiver_amount += chunk["receiver_total_amount"].sum()

    missing_values += chunk.isnull().sum().sum()

    print(f"Validated chunk {chunk_number}")

print("\nVALIDATION RESULTS")
print("Total account records:", total_rows)
print("Total sender transactions:", sender_count)
print("Total receiver transactions:", receiver_count)
print("Total sender amount:", round(sender_amount, 2))
print("Total receiver amount:", round(receiver_amount, 2))
print("Total missing values:", missing_values)

print("\nVALIDATION CHECKS")

print("Account count correct:", total_rows == 9073900)

print("Sender transaction count correct:",
      sender_count == 6362620)

print("Receiver transaction count correct:",
      receiver_count == 6362620)

print("Sender and receiver amounts match:",
      abs(sender_amount - receiver_amount) < 0.01)

print("No missing values:", missing_values == 0)

print("\nFull graph feature validation completed!")

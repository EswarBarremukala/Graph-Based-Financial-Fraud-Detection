
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "paysim_cleaned.csv"
)

REPORT_PATH = PROJECT_ROOT / "reports"

transaction_counts = {}

for chunk in pd.read_csv(
    DATASET_PATH,
    usecols=["type"],
    chunksize=100000
):

    counts = chunk["type"].value_counts()

    for transaction_type, count in counts.items():

        transaction_counts[transaction_type] = (
            transaction_counts.get(transaction_type, 0)
            + int(count)
        )

print("=" * 55)
print("TRANSACTION TYPE DISTRIBUTION")
print("=" * 55)

for transaction_type, count in sorted(
    transaction_counts.items(),
    key=lambda item: item[1],
    reverse=True
):

    print(f"{transaction_type}: {count:,}")

# Create chart
plt.figure(figsize=(10, 6))

types = list(transaction_counts.keys())
counts = list(transaction_counts.values())

bars = plt.bar(types, counts)

plt.title("Transaction Type Distribution")
plt.xlabel("Transaction Type")
plt.ylabel("Number of Transactions")

plt.xticks(rotation=20)
plt.grid(axis="y", linestyle="--", alpha=0.4)

for bar, value in zip(bars, counts):

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{value:,}",
        ha="center",
        va="bottom"
    )

plt.tight_layout()

REPORT_PATH.mkdir(parents=True, exist_ok=True)

chart_path = REPORT_PATH / "transaction_type_distribution.png"

plt.savefig(chart_path, dpi=300)
plt.show()

print("\nChart saved at:", chart_path)
print("\nTransaction type analysis completed!")

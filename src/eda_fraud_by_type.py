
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

results = {}

for chunk in pd.read_csv(
    DATASET_PATH,
    usecols=["type", "isFraud"],
    chunksize=100000
):

    grouped = chunk.groupby(
        ["type", "isFraud"]
    ).size()

    for (transaction_type, fraud_label), count in grouped.items():

        key = (transaction_type, fraud_label)

        results[key] = (
            results.get(key, 0) + int(count)
        )

transaction_types = sorted(
    chunk["type"].unique()
)

fraud_rates = {}

print("=" * 60)
print("FRAUD PERCENTAGE BY TRANSACTION TYPE")
print("=" * 60)

for transaction_type in transaction_types:

    legitimate = results.get((transaction_type, 0), 0)
    fraud = results.get((transaction_type, 1), 0)

    total = legitimate + fraud

    fraud_rate = (fraud / total) * 100

    fraud_rates[transaction_type] = fraud_rate

    print(f"\nTransaction Type: {transaction_type}")
    print("Total Transactions:", total)
    print("Fraudulent Transactions:", fraud)
    print("Legitimate Transactions:", legitimate)
    print(f"Fraud Percentage: {fraud_rate:.6f}%")

# Create chart
plt.figure(figsize=(10, 6))

bars = plt.bar(
    fraud_rates.keys(),
    fraud_rates.values()
)

plt.title("Fraud Percentage by Transaction Type")
plt.xlabel("Transaction Type")
plt.ylabel("Fraud Percentage (%)")

plt.grid(axis="y", linestyle="--", alpha=0.4)

for bar, value in zip(bars, fraud_rates.values()):

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{value:.4f}%",
        ha="center",
        va="bottom"
    )

plt.tight_layout()

REPORT_PATH.mkdir(parents=True, exist_ok=True)

chart_path = REPORT_PATH / "fraud_percentage_by_type.png"

plt.savefig(chart_path, dpi=300)
plt.show()

print("\nChart saved at:", chart_path)
print("\nFraud percentage analysis completed!")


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

# Read only the fraud label column
fraud_counts = pd.Series(dtype="int64")

for chunk in pd.read_csv(
    DATASET_PATH,
    usecols=["isFraud"],
    chunksize=100000
):

    counts = chunk["isFraud"].value_counts()

    fraud_counts = fraud_counts.add(
        counts,
        fill_value=0
    )

fraud_counts = fraud_counts.sort_index()

labels = ["Legitimate", "Fraudulent"]
values = [
    int(fraud_counts.get(0, 0)),
    int(fraud_counts.get(1, 0))
]

print("=" * 55)
print("FRAUD DISTRIBUTION ANALYSIS")
print("=" * 55)

total = sum(values)

for label, count in zip(labels, values):
    percentage = count / total * 100

    print(f"{label}: {count:,} ({percentage:.4f}%)")

# Create bar chart
plt.figure(figsize=(9, 6))

bars = plt.bar(
    labels,
    values
)

plt.title("Fraud vs Legitimate Transactions")
plt.xlabel("Transaction Category")
plt.ylabel("Number of Transactions")

plt.grid(axis="y", linestyle="--", alpha=0.4)

for bar, value in zip(bars, values):

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{value:,}",
        ha="center",
        va="bottom"
    )

plt.tight_layout()

REPORT_PATH.mkdir(parents=True, exist_ok=True)

chart_path = REPORT_PATH / "fraud_distribution.png"

plt.savefig(chart_path, dpi=300)

plt.show()

print("\nChart saved at:", chart_path)
print("\nFraud distribution analysis completed!")

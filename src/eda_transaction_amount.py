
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

total_count = 0
total_amount = 0
minimum_amount = float("inf")
maximum_amount = float("-inf")

sampled_amounts = []

for chunk in pd.read_csv(
    DATASET_PATH,
    usecols=["amount"],
    chunksize=100000
):

    amounts = chunk["amount"]

    total_count += len(amounts)
    total_amount += amounts.sum()

    minimum_amount = min(
        minimum_amount,
        amounts.min()
    )

    maximum_amount = max(
        maximum_amount,
        amounts.max()
    )

    # Sample a small number of records per chunk
    sampled_amounts.extend(
        amounts.sample(
            n=min(1000, len(amounts)),
            random_state=42
        ).tolist()
    )

average_amount = total_amount / total_count

sample_df = pd.Series(sampled_amounts)

median_amount = sample_df.median()

print("=" * 55)
print("TRANSACTION AMOUNT ANALYSIS")
print("=" * 55)

print("Total Transactions:", total_count)
print("Minimum Amount:", minimum_amount)
print("Maximum Amount:", maximum_amount)
print("Average Amount:", round(average_amount, 2))
print("Sample Median Amount:", round(median_amount, 2))

# Histogram using sampled transactions
plt.figure(figsize=(10, 6))

plt.hist(
    sample_df,
    bins=50,
    edgecolor="black"
)

plt.title("Transaction Amount Distribution (Sample)")
plt.xlabel("Transaction Amount")
plt.ylabel("Frequency")

plt.grid(axis="y", linestyle="--", alpha=0.4)

plt.tight_layout()

REPORT_PATH.mkdir(parents=True, exist_ok=True)

chart_path = REPORT_PATH / "transaction_amount_distribution.png"

plt.savefig(chart_path, dpi=300)
plt.show()

print("\nChart saved at:", chart_path)
print("\nTransaction amount analysis completed!")

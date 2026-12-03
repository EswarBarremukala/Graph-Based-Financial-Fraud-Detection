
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

fraud_amounts = []
legitimate_amounts = []

for chunk in pd.read_csv(
    DATASET_PATH,
    usecols=["amount", "isFraud"],
    chunksize=100000
):

    fraud = chunk.loc[
        chunk["isFraud"] == 1, "amount"
    ]

    legitimate = chunk.loc[
        chunk["isFraud"] == 0, "amount"
    ]

    fraud_amounts.extend(fraud.tolist())
    legitimate_amounts.extend(legitimate.tolist())

fraud_series = pd.Series(fraud_amounts)
legitimate_series = pd.Series(legitimate_amounts)

print("=" * 60)
print("FRAUD VS LEGITIMATE TRANSACTION AMOUNT ANALYSIS")
print("=" * 60)

print("\nFRAUDULENT TRANSACTIONS")
print("Count:", len(fraud_series))
print("Average:", round(fraud_series.mean(), 2))
print("Median:", round(fraud_series.median(), 2))
print("Minimum:", round(fraud_series.min(), 2))
print("Maximum:", round(fraud_series.max(), 2))

print("\nLEGITIMATE TRANSACTIONS")
print("Count:", len(legitimate_series))
print("Average:", round(legitimate_series.mean(), 2))
print("Median:", round(legitimate_series.median(), 2))
print("Minimum:", round(legitimate_series.min(), 2))
print("Maximum:", round(legitimate_series.max(), 2))

# Box plot using a sample of legitimate transactions
legitimate_sample = legitimate_series.sample(
    n=min(20000, len(legitimate_series)),
    random_state=42
)

plt.figure(figsize=(10, 6))

plt.boxplot(
    [legitimate_sample, fraud_series],
    tick_labels=["Legitimate", "Fraudulent"],
    showfliers=False
)

plt.title("Transaction Amount: Fraud vs Legitimate")
plt.xlabel("Transaction Category")
plt.ylabel("Transaction Amount")

plt.grid(axis="y", linestyle="--", alpha=0.4)

plt.tight_layout()

REPORT_PATH.mkdir(parents=True, exist_ok=True)

chart_path = (
    REPORT_PATH
    / "fraud_vs_legitimate_amount.png"
)

plt.savefig(chart_path, dpi=300)
plt.show()

print("\nChart saved at:", chart_path)
print("\nAnalysis completed successfully!")

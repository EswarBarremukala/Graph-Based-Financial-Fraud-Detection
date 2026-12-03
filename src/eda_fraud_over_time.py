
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

fraud_by_step = {}

for chunk in pd.read_csv(
    DATASET_PATH,
    usecols=["step", "isFraud"],
    chunksize=100000
):

    fraud_data = chunk[chunk["isFraud"] == 1]

    step_counts = fraud_data.groupby("step").size()

    for step, count in step_counts.items():
        fraud_by_step[step] = (
            fraud_by_step.get(step, 0) + count
        )

fraud_df = pd.DataFrame(
    list(fraud_by_step.items()),
    columns=["step", "fraud_count"]
)

fraud_df = fraud_df.sort_values("step")

print("=" * 55)
print("FRAUD DISTRIBUTION OVER TIME")
print("=" * 55)

print("Total fraud transactions:", fraud_df["fraud_count"].sum())
print("Number of time steps with fraud:", len(fraud_df))

print("\nTop 10 time steps by fraud count:")

print(
    fraud_df.nlargest(10, "fraud_count").to_string(index=False)
)

plt.figure(figsize=(12, 6))

plt.plot(
    fraud_df["step"],
    fraud_df["fraud_count"],
    linewidth=1
)

plt.title("Fraudulent Transactions Over Time")
plt.xlabel("Time Step")
plt.ylabel("Number of Fraudulent Transactions")

plt.grid(True, linestyle="--", alpha=0.4)

plt.tight_layout()

REPORT_PATH.mkdir(parents=True, exist_ok=True)

chart_path = REPORT_PATH / "fraud_over_time.png"

plt.savefig(chart_path, dpi=300)
plt.show()

print("\nChart saved at:", chart_path)
print("\nAnalysis completed successfully!")

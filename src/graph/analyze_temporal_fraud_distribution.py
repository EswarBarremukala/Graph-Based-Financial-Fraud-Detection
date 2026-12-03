
import pandas as pd

FILE = (
    "data/processed/"
    "transactions_with_temporal_graph_features.csv"
)

CHUNK_SIZE = 100_000

fraud_by_step = {}
transactions_by_step = {}

print("Analyzing fraud distribution across time...")

for chunk in pd.read_csv(FILE, chunksize=CHUNK_SIZE):

    grouped = chunk.groupby("step").agg(
        transactions=("isFraud", "size"),
        frauds=("isFraud", "sum")
    )

    for step, row in grouped.iterrows():
        step = int(step)

        transactions_by_step[step] = (
            transactions_by_step.get(step, 0)
            + int(row["transactions"])
        )

        fraud_by_step[step] = (
            fraud_by_step.get(step, 0)
            + int(row["frauds"])
        )

print("\n========== TIME DISTRIBUTION ==========")

ranges = [
    ("Training period", 1, 520),
    ("Validation period", 521, 632),
    ("Testing period", 633, 743)
]

for name, start, end in ranges:

    total = sum(
        transactions_by_step.get(s, 0)
        for s in range(start, end + 1)
    )

    fraud = sum(
        fraud_by_step.get(s, 0)
        for s in range(start, end + 1)
    )

    print(f"\n{name}: Steps {start}-{end}")
    print("Transactions:", total)
    print("Fraud transactions:", fraud)
    print(
        "Fraud percentage:",
        round(fraud / total * 100, 5) if total else 0
    )

fraud_steps = [
    step for step, count in fraud_by_step.items()
    if count > 0
]

print("\n========== FRAUD STEP DETAILS ==========")
print("First fraud step:", min(fraud_steps))
print("Last fraud step:", max(fraud_steps))
print("Steps containing fraud:", len(fraud_steps))
print("Total fraud transactions:", sum(fraud_by_step.values()))

print("\nAnalysis completed.")

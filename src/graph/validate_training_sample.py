
import pandas as pd

FILE = "data/processed/model_data/train_sampled.csv"

total = 0
fraud = 0
legitimate = 0
min_step = float("inf")
max_step = float("-inf")
invalid_labels = 0

print("Validating sampled training dataset...")

for chunk in pd.read_csv(FILE, chunksize=20000):

    total += len(chunk)

    fraud += int((chunk["isFraud"] == 1).sum())
    legitimate += int((chunk["isFraud"] == 0).sum())

    min_step = min(min_step, chunk["step"].min())
    max_step = max(max_step, chunk["step"].max())

    invalid_labels += int(
        (~chunk["isFraud"].isin([0, 1])).sum()
    )

print("\n========== SAMPLE VALIDATION ==========")
print("Total records:", total)
print("Fraud records:", fraud)
print("Legitimate records:", legitimate)
print("Fraud percentage:", round(fraud / total * 100, 4))
print("First training step:", min_step)
print("Last training step:", max_step)
print("Invalid labels:", invalid_labels)

print("\nValidation completed.")

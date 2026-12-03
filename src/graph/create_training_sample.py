
import pandas as pd
from pathlib import Path

INPUT_FILE = Path(
    "data/processed/model_data/train.csv"
)

OUTPUT_FILE = Path(
    "data/processed/model_data/train_sampled.csv"
)

CHUNK_SIZE = 100_000
LEGITIMATE_SAMPLE_RATE = 0.02

if OUTPUT_FILE.exists():
    raise FileExistsError(
        f"{OUTPUT_FILE} already exists. "
        "Rename it before running."
    )

total_fraud = 0
total_legitimate = 0
total_rows = 0

print("Creating memory-efficient training sample...")
print("Keeping all fraud transactions.")
print("Sampling 2% of legitimate transactions.")

for chunk_number, chunk in enumerate(
    pd.read_csv(INPUT_FILE, chunksize=CHUNK_SIZE),
    start=1
):
    fraud = chunk[chunk["isFraud"] == 1]

    legitimate = chunk[chunk["isFraud"] == 0].sample(
        frac=LEGITIMATE_SAMPLE_RATE,
        random_state=42 + chunk_number
    )

    selected = pd.concat(
        [fraud, legitimate]
    ).sort_index()

    selected.to_csv(
        OUTPUT_FILE,
        mode="w" if chunk_number == 1 else "a",
        header=chunk_number == 1,
        index=False
    )

    fraud_count = len(fraud)
    legitimate_count = len(legitimate)

    total_fraud += fraud_count
    total_legitimate += legitimate_count
    total_rows += len(selected)

    print(
        f"Chunk {chunk_number} | "
        f"Fraud: {total_fraud} | "
        f"Legitimate: {total_legitimate} | "
        f"Sample rows: {total_rows}"
    )

print("\n========== SAMPLE CREATION COMPLETE ==========")
print("Total sampled rows:", total_rows)
print("Fraud transactions:", total_fraud)
print("Legitimate transactions:", total_legitimate)
print(
    "Fraud percentage:",
    round(total_fraud / total_rows * 100, 4)
)
print("Output file:", OUTPUT_FILE)
print(
    "File size (MB):",
    round(OUTPUT_FILE.stat().st_size / (1024 * 1024), 2)
)

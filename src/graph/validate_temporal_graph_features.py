
import csv
import math
from pathlib import Path

FILE_PATH = Path(
    "data/processed/temporal_graph_features.csv"
)

expected_columns = [
    "row_id",
    "previous_sender_transaction_count",
    "previous_receiver_transaction_count",
    "previous_sender_unique_receivers",
    "previous_receiver_unique_senders",
    "previous_sender_total_amount",
    "previous_receiver_total_amount",
]

row_count = 0
invalid_rows = 0
negative_values = 0
row_id_errors = 0
blank_values = 0

feature_min = [float("inf")] * 6
feature_max = [float("-inf")] * 6

print("Starting temporal feature validation...")

with open(FILE_PATH, "r", newline="", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    if reader.fieldnames != expected_columns:
        raise ValueError(
            f"Unexpected columns: {reader.fieldnames}"
        )

    for row in reader:
        row_count += 1

        try:
            row_id = int(row["row_id"])

            if row_id != row_count - 1:
                row_id_errors += 1

            for i, column in enumerate(expected_columns[1:]):
                value_text = row[column]

                if value_text == "":
                    blank_values += 1
                    continue

                value = float(value_text)

                if not math.isfinite(value):
                    invalid_rows += 1
                    continue

                if value < 0:
                    negative_values += 1

                feature_min[i] = min(feature_min[i], value)
                feature_max[i] = max(feature_max[i], value)

        except (ValueError, TypeError):
            invalid_rows += 1

print("\n========== VALIDATION RESULTS ==========")
print("Total rows:", row_count)
print("Expected rows:", 6362620)
print("Row count correct:", row_count == 6362620)
print("Row ID errors:", row_id_errors)
print("Invalid values:", invalid_rows)
print("Blank feature values:", blank_values)
print("Negative feature values:", negative_values)

print("\nFeature ranges:")

for i, column in enumerate(expected_columns[1:]):
    print(
        column,
        "| Min:", feature_min[i],
        "| Max:", feature_max[i]
    )

print("\nValidation completed.")

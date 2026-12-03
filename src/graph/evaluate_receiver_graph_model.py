
import json
import joblib
import pandas as pd

from pathlib import Path
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    precision_recall_curve
)

DATA_DIR = Path("data/processed/model_data")
MODEL_DIR = Path("models")
REPORT_DIR = Path("reports")

print("Loading receiver-only model and validation data...")

model = joblib.load(
    MODEL_DIR / "receiver_graph_temporal_rf.joblib"
)

validation = pd.read_csv(DATA_DIR / "validation.csv")

features = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest",
    "previous_receiver_transaction_count",
    "previous_receiver_unique_senders",
    "previous_receiver_total_amount"
]

y_val = validation["isFraud"].to_numpy()

val_probabilities = model.predict_proba(
    validation[features]
)[:, 1]

precision, recall, thresholds = precision_recall_curve(
    y_val, val_probabilities
)

# Select best F1 threshold using validation only
f1_scores = (
    2 * precision[:-1] * recall[:-1]
    / (precision[:-1] + recall[:-1] + 1e-12)
)

best_index = f1_scores.argmax()
best_f1_threshold = thresholds[best_index]

# Select highest precision while retaining at least 95% recall
eligible = [
    i for i in range(len(thresholds))
    if recall[i] >= 0.95
]

if not eligible:
    raise ValueError("No threshold achieves 95% validation recall.")

high_recall_index = max(
    eligible,
    key=lambda i: precision[i]
)

high_recall_threshold = thresholds[high_recall_index]

threshold_data = {
    "best_f1_threshold": float(best_f1_threshold),
    "high_recall_threshold": float(high_recall_threshold)
}

with open(
    REPORT_DIR / "receiver_graph_thresholds.json", "w"
) as file:
    json.dump(threshold_data, file, indent=4)

print("\nValidation thresholds:")
print(threshold_data)

# Now evaluate the untouched test dataset
del validation, val_probabilities

print("\nLoading test dataset...")

test = pd.read_csv(DATA_DIR / "test.csv")
y_test = test["isFraud"].to_numpy()

probabilities = model.predict_proba(
    test[features]
)[:, 1]

results = {
    "average_precision": float(
        average_precision_score(y_test, probabilities)
    ),
    "roc_auc": float(
        roc_auc_score(y_test, probabilities)
    )
}

for strategy, threshold in threshold_data.items():

    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    ).ravel()

    results[strategy] = {
        "threshold": threshold,
        "precision": float(
            precision_score(y_test, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y_test, predictions, zero_division=0)
        ),
        "f1": float(
            f1_score(y_test, predictions, zero_division=0)
        ),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp)
    }

    print(f"\n{strategy.upper()}")
    for key, value in results[strategy].items():
        print(f"{key}: {value}")

results_path = REPORT_DIR / "receiver_graph_test_evaluation.json"

with open(results_path, "w") as file:
    json.dump(results, file, indent=4)

print("\nAverage Precision:", results["average_precision"])
print("ROC-AUC:", results["roc_auc"])
print("Final report:", results_path)
print("\nReceiver-only test evaluation completed.")

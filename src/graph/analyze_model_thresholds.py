
import gc
import json
import joblib
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.metrics import (
    precision_recall_curve,
    confusion_matrix,
    average_precision_score
)

DATA_DIR = Path("data/processed/model_data")
MODEL_DIR = Path("models")
REPORT_DIR = Path("reports")

validation = pd.read_csv(DATA_DIR / "validation.csv")

baseline_features = [
    "step", "type", "amount",
    "oldbalanceOrg", "oldbalanceDest"
]

graph_features = baseline_features + [
    "previous_sender_transaction_count",
    "previous_receiver_transaction_count",
    "previous_sender_unique_receivers",
    "previous_receiver_unique_senders",
    "previous_sender_total_amount",
    "previous_receiver_total_amount"
]

y_true = validation["isFraud"].to_numpy()

model_configs = {
    "baseline": baseline_features,
    "graph_enhanced": graph_features
}

results = {}

for name, features in model_configs.items():

    print(f"\n========== {name.upper()} ==========")

    model_path = MODEL_DIR / f"{name}_temporal_rf.joblib"
    model = joblib.load(model_path)

    probabilities = model.predict_proba(
        validation[features]
    )[:, 1]

    precision, recall, thresholds = precision_recall_curve(
        y_true, probabilities
    )

    # Threshold that maximizes F1
    f1_scores = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-12)
    )

    best_f1_index = np.argmax(f1_scores)
    best_f1_threshold = thresholds[best_f1_index]

    # Best precision while maintaining at least 95% recall
    eligible = np.where(recall[:-1] >= 0.95)[0]

    if len(eligible):
        best_precision_index = eligible[
            np.argmax(precision[eligible])
        ]
        high_recall_threshold = thresholds[best_precision_index]
        high_recall_precision = precision[best_precision_index]
        high_recall_value = recall[best_precision_index]
    else:
        high_recall_threshold = None
        high_recall_precision = None
        high_recall_value = None

    # Evaluate at best F1 threshold
    predictions = (
        probabilities >= best_f1_threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()

    results[name] = {
        "average_precision": float(
            average_precision_score(y_true, probabilities)
        ),
        "best_f1_threshold": float(best_f1_threshold),
        "best_f1": float(f1_scores[best_f1_index]),
        "precision_at_best_f1": float(
            precision[best_f1_index]
        ),
        "recall_at_best_f1": float(
            recall[best_f1_index]
        ),
        "high_recall_threshold": (
            float(high_recall_threshold)
            if high_recall_threshold is not None else None
        ),
        "precision_at_95_percent_recall": (
            float(high_recall_precision)
            if high_recall_precision is not None else None
        ),
        "actual_recall_at_selected_threshold": (
            float(high_recall_value)
            if high_recall_value is not None else None
        ),
        "confusion_matrix_at_best_f1": {
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp)
        }
    }

    print("Average Precision:", results[name]["average_precision"])
    print("Best F1 threshold:", best_f1_threshold)
    print("Best F1:", f1_scores[best_f1_index])
    print("Precision:", precision[best_f1_index])
    print("Recall:", recall[best_f1_index])
    print("Threshold for high recall:", high_recall_threshold)
    print("Precision at high recall:", high_recall_precision)
    print("Confusion matrix:", results[name]["confusion_matrix_at_best_f1"])

    del model, probabilities, predictions
    gc.collect()

output = REPORT_DIR / "threshold_analysis.json"

with open(output, "w") as file:
    json.dump(results, file, indent=4)

print("\nThreshold analysis saved:", output)
print("\nAnalysis completed. Test dataset remains untouched.")

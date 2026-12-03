
import json
import gc
import joblib
import pandas as pd

from pathlib import Path
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

DATA_DIR = Path("data/processed/model_data")
MODEL_DIR = Path("models")
REPORT_DIR = Path("reports")

# Load untouched test dataset
test = pd.read_csv(DATA_DIR / "test.csv")
y_test = test["isFraud"]

# Load validation-selected thresholds
with open(REPORT_DIR / "threshold_analysis.json") as file:
    threshold_results = json.load(file)

baseline_features = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest"
]

graph_features = baseline_features + [
    "previous_sender_transaction_count",
    "previous_receiver_transaction_count",
    "previous_sender_unique_receivers",
    "previous_receiver_unique_senders",
    "previous_sender_total_amount",
    "previous_receiver_total_amount"
]

models = {
    "baseline": baseline_features,
    "graph_enhanced": graph_features
}

final_results = {}

print("========== FINAL TEST EVALUATION ==========")
print("Test transactions:", len(test))
print("Test fraud cases:", int(y_test.sum()))

for name, features in models.items():

    print(f"\n========== {name.upper()} ==========")

    model_path = MODEL_DIR / f"{name}_temporal_rf.joblib"
    model = joblib.load(model_path)

    probabilities = model.predict_proba(
        test[features]
    )[:, 1]

    # Thresholds were selected using validation only
    best_f1_threshold = threshold_results[name][
        "best_f1_threshold"
    ]

    high_recall_threshold = threshold_results[name][
        "high_recall_threshold"
    ]

    result = {
        "average_precision": float(
            average_precision_score(y_test, probabilities)
        ),
        "roc_auc": float(
            roc_auc_score(y_test, probabilities)
        ),
        "best_f1_threshold": best_f1_threshold
    }

    for strategy, threshold in [
        ("best_f1", best_f1_threshold),
        ("high_recall", high_recall_threshold)
    ]:

        if threshold is None:
            continue

        predictions = (
            probabilities >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1]
        ).ravel()

        result[strategy] = {
            "threshold": float(threshold),
            "precision": float(
                precision_score(
                    y_test, predictions, zero_division=0
                )
            ),
            "recall": float(
                recall_score(
                    y_test, predictions, zero_division=0
                )
            ),
            "f1": float(
                f1_score(
                    y_test, predictions, zero_division=0
                )
            ),
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp)
        }

        print(f"\n{strategy.upper()} STRATEGY")
        for key, value in result[strategy].items():
            print(f"{key}: {value}")

    final_results[name] = result

    print("\nAverage Precision:", result["average_precision"])
    print("ROC-AUC:", result["roc_auc"])

    del model, probabilities
    gc.collect()

output_file = REPORT_DIR / "final_test_evaluation.json"

with open(output_file, "w") as file:
    json.dump(final_results, file, indent=4)

print("\n========== EVALUATION COMPLETED ==========")
print("Report saved:", output_file)
print("Test data was not used for threshold selection.")


import json
import csv
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

baseline_file = BASE_DIR / "reports" / "final_test_evaluation.json"
receiver_file = BASE_DIR / "reports" / "receiver_graph_test_evaluation.json"

output_file = BASE_DIR / "reports" / "final_three_model_comparison.csv"

with open(baseline_file, "r") as f:
    baseline_data = json.load(f)

with open(receiver_file, "r") as f:
    receiver_data = json.load(f)


def extract_results(name, data):
    # Support both JSON structures
    best = data.get("best_f1", data.get("best_f1_threshold"))
    high = data.get("high_recall", data.get("high_recall_threshold"))

    if best is None or high is None:
        raise ValueError(f"Missing threshold results for {name}")

    return {
        "Model": name,
        "Average Precision": data["average_precision"],
        "ROC-AUC": data["roc_auc"],
        "Best F1 Threshold": best["threshold"],
        "Best F1 Precision": best["precision"],
        "Best F1 Recall": best["recall"],
        "Best F1 Score": best["f1"],
        "High Recall Threshold": high["threshold"],
        "High Recall Precision": high["precision"],
        "High Recall": high["recall"],
        "High Recall F1": high["f1"],
    }


results = [
    extract_results("Baseline Random Forest", baseline_data["baseline"]),
    extract_results("Full Graph Random Forest", baseline_data["graph_enhanced"]),
    extract_results("Receiver Graph Random Forest", receiver_data),
]

results.sort(key=lambda x: x["Average Precision"], reverse=True)

with open(output_file, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print("\nFINAL THREE-MODEL COMPARISON")
print("=" * 65)

for result in results:
    print(f"\nModel: {result['Model']}")
    print(f"Average Precision: {result['Average Precision']:.4f}")
    print(f"ROC-AUC: {result['ROC-AUC']:.4f}")
    print(f"Best F1: {result['Best F1 Score']:.4f}")
    print(f"Best F1 Precision: {result['Best F1 Precision']:.4f}")
    print(f"Best F1 Recall: {result['Best F1 Recall']:.4f}")
    print(f"High Recall Precision: {result['High Recall Precision']:.4f}")
    print(f"High Recall: {result['High Recall']:.4f}")

print("\nCSV successfully created:")
print(output_file)

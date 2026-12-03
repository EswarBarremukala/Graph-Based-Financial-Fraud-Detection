
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

REPORT_PATH = PROJECT_ROOT / "reports"

results = {
    "Model": [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest"
    ],
    "Accuracy": [
        0.96,
        0.99,
        0.99
    ],
    "Precision": [
        0.03,
        0.15,
        0.11
    ],
    "Recall": [
        0.92,
        0.99,
        1635 / 1643
    ],
    "F1_Score": [
        0.06,
        0.27,
        0.21
    ],
    "ROC_AUC": [
        0.9874,
        0.9966,
        0.9996
    ],
    "PR_AUC": [
        0.5717,
        0.6102,
        0.9315
    ],
    "False_Positives": [
        48991,
        8964,
        12634
    ],
    "False_Negatives": [
        130,
        9,
        8
    ]
}

df = pd.DataFrame(results)

REPORT_PATH.mkdir(parents=True, exist_ok=True)

output_path = REPORT_PATH / "model_comparison.csv"

df.to_csv(output_path, index=False)

print("=" * 60)
print("MACHINE LEARNING MODEL COMPARISON")
print("=" * 60)

print(df.to_string(index=False))

print("\nComparison report saved at:", output_path)

print("\nModel comparison completed successfully!")

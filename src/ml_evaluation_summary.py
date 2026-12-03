
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

REPORT_PATH = PROJECT_ROOT / "reports"

comparison_path = REPORT_PATH / "model_comparison.csv"
importance_path = REPORT_PATH / "feature_importance.csv"

comparison_df = pd.read_csv(comparison_path)
importance_df = pd.read_csv(importance_path)

print("=" * 65)
print("TRADITIONAL MACHINE LEARNING EVALUATION SUMMARY")
print("=" * 65)

print("\n1. MODEL PERFORMANCE COMPARISON")

print(comparison_df.to_string(index=False))

print("\n2. BEST MODEL BY EVALUATION METRIC")

for metric in ["Precision", "Recall", "F1_Score", "ROC_AUC", "PR_AUC"]:
    best_row = comparison_df.loc[
        comparison_df[metric].idxmax()
    ]

    print(
        f"{metric}: {best_row['Model']} "
        f"({best_row[metric]:.4f})"
    )

print("\n3. TOP 5 RANDOM FOREST FEATURES")

print(
    importance_df.head(5).to_string(index=False)
)

summary = """
IMPORTANT OBSERVATIONS

1. Logistic Regression provides a baseline.
2. Decision Tree achieves the highest fraud precision
   and F1-score among the three experiments.
3. Random Forest achieves the highest recall,
   ROC-AUC and PR-AUC.
4. Sender balance features are highly important
   in the Random Forest model.
5. Fraud detection requires balancing precision and recall.
6. These models use sampled training data and a full
   stratified holdout test set.
7. Post-transaction balance features may cause temporal
   data leakage for pre-transaction prediction.

LIMITATIONS

- Results are based on simulated PaySim data.
- Model performance requires further validation.
- Threshold optimization is still pending.
- Feature importance does not establish causation.
- Graph-based detection has not yet been evaluated.
"""

output_path = REPORT_PATH / "ml_evaluation_summary.txt"

with open(output_path, "w", encoding="utf-8") as file:
    file.write(summary)

print(summary)

print("\nEvaluation summary saved at:", output_path)

print("\nEvaluation summary completed successfully!")


import pandas as pd
import joblib

from pathlib import Path

MODEL_FILE = Path(
    "models/graph_enhanced_temporal_rf.joblib"
)

OUTPUT_FILE = Path(
    "reports/graph_feature_importance.csv"
)

print("Loading graph-enhanced model...")

pipeline = joblib.load(MODEL_FILE)

preprocessor = pipeline.named_steps["preprocessing"]
classifier = pipeline.named_steps["classifier"]

feature_names = preprocessor.get_feature_names_out()

importance = classifier.feature_importances_

results = pd.DataFrame({
    "feature": feature_names,
    "importance": importance
})

results = results.sort_values(
    "importance",
    ascending=False
)

results.to_csv(OUTPUT_FILE, index=False)

print("\n========== TOP 15 FEATURES ==========")
print(results.head(15).to_string(index=False))

print("\n========== GRAPH FEATURE IMPORTANCE ==========")

graph_results = results[
    results["feature"].str.contains("previous_")
]

print(graph_results.to_string(index=False))

print(
    "\nTotal graph feature importance:",
    round(graph_results["importance"].sum(), 6)
)

print("\nReport saved:", OUTPUT_FILE)
print("\nAnalysis completed.")

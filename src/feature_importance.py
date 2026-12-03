
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "random_forest.pkl"
)

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ml_dataset.csv"
)

REPORT_PATH = PROJECT_ROOT / "reports"

print("=" * 60)
print("RANDOM FOREST FEATURE IMPORTANCE")
print("=" * 60)

# Load model
model = joblib.load(MODEL_PATH)

# Get feature names
df = pd.read_csv(
    DATASET_PATH,
    nrows=5
)

X = df.drop(columns=["isFraud"])

feature_names = X.columns

# Extract importance
importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nTOP 10 IMPORTANT FEATURES")

print(
    importance_df.head(10).to_string(index=False)
)

# Save complete importance report
REPORT_PATH.mkdir(parents=True, exist_ok=True)

csv_path = REPORT_PATH / "feature_importance.csv"

importance_df.to_csv(csv_path, index=False)

# Plot top 10 features
top_features = importance_df.head(10).sort_values(
    by="Importance",
    ascending=True
)

plt.figure(figsize=(10, 6))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.title("Random Forest Feature Importance")
plt.xlabel("Importance Score")
plt.ylabel("Features")

plt.tight_layout()

chart_path = REPORT_PATH / "feature_importance.png"

plt.savefig(chart_path, dpi=300)

plt.show()

print("\nCSV saved at:", csv_path)
print("Chart saved at:", chart_path)

print("\nFeature importance analysis completed!")

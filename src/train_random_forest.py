
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ml_dataset.csv"
)

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "random_forest.pkl"
)

print("=" * 60)
print("RANDOM FOREST MODEL TRAINING")
print("=" * 60)

# Load dataset
df = pd.read_csv(DATASET_PATH)

X = df.drop(columns=["isFraud"])
y = df["isFraud"]

# Stratified train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Create training sample
train_data = X_train.copy()
train_data["isFraud"] = y_train

fraud_data = train_data[
    train_data["isFraud"] == 1
]

legitimate_data = train_data[
    train_data["isFraud"] == 0
]

legitimate_sample = legitimate_data.sample(
    n=100000,
    random_state=42
)

balanced_data = pd.concat(
    [fraud_data, legitimate_sample],
    ignore_index=True
)

X_sample = balanced_data.drop(columns=["isFraud"])
y_sample = balanced_data["isFraud"]

print("\nTraining sample:")
print("Fraud:", (y_sample == 1).sum())
print("Legitimate:", (y_sample == 0).sum())

# Create Random Forest
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=15,
    min_samples_leaf=10,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

print("\nTraining Random Forest...")

model.fit(X_sample, y_sample)

print("Training completed!")

# Evaluate on full test dataset
print("\nEvaluating on full test dataset...")

y_pred = model.predict(X_test)

y_probability = model.predict_proba(X_test)[:, 1]

print("\nCONFUSION MATRIX")
print(confusion_matrix(y_test, y_pred))

print("\nCLASSIFICATION REPORT")

print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)

print(
    "ROC-AUC:",
    round(roc_auc_score(y_test, y_probability), 4)
)

print(
    "PR-AUC:",
    round(average_precision_score(y_test, y_probability), 4)
)

# Save model
MODEL_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

joblib.dump(model, MODEL_PATH)

print("\nModel saved at:", MODEL_PATH)

print("\nRandom Forest completed successfully!")


import gc
import pandas as pd
import joblib

from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score
)

DATA_DIR = Path("data/processed/model_data")
MODEL_DIR = Path("models")
REPORT_DIR = Path("reports")

train = pd.read_csv(DATA_DIR / "train_sampled.csv")
validation = pd.read_csv(DATA_DIR / "validation.csv")

baseline_features = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest"
]

receiver_features = baseline_features + [
    "previous_receiver_transaction_count",
    "previous_receiver_unique_senders",
    "previous_receiver_total_amount"
]

categorical_features = ["type"]

print("Training receiver-only graph model...")
print("Training rows:", len(train))
print("Validation rows:", len(validation))
print("Total features:", len(receiver_features))

numeric_features = [
    col for col in receiver_features
    if col not in categorical_features
]

preprocessing = ColumnTransformer(
    transformers=[
        ("numeric", "passthrough", numeric_features),
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ]
)

classifier = RandomForestClassifier(
    n_estimators=120,
    max_depth=16,
    min_samples_leaf=2,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1
)

pipeline = Pipeline([
    ("preprocessing", preprocessing),
    ("classifier", classifier)
])

X_train = train[receiver_features]
y_train = train["isFraud"]

X_val = validation[receiver_features]
y_val = validation["isFraud"]

pipeline.fit(X_train, y_train)

probabilities = pipeline.predict_proba(X_val)[:, 1]
predictions = (probabilities >= 0.5).astype(int)

results = {
    "average_precision": average_precision_score(
        y_val, probabilities
    ),
    "roc_auc": roc_auc_score(
        y_val, probabilities
    ),
    "precision_at_0.5": precision_score(
        y_val, predictions, zero_division=0
    ),
    "recall_at_0.5": recall_score(
        y_val, predictions, zero_division=0
    ),
    "f1_at_0.5": f1_score(
        y_val, predictions, zero_division=0
    )
}

print("\n========== RECEIVER-ONLY RESULTS ==========")

for metric, value in results.items():
    print(f"{metric}: {value:.6f}")

model_path = MODEL_DIR / "receiver_graph_temporal_rf.joblib"

joblib.dump(pipeline, model_path)

print("\nModel saved:", model_path)

# Save feature importance
names = pipeline.named_steps[
    "preprocessing"
].get_feature_names_out()

importance = pipeline.named_steps[
    "classifier"
].feature_importances_

importance_df = pd.DataFrame({
    "feature": names,
    "importance": importance
}).sort_values("importance", ascending=False)

importance_path = REPORT_DIR / "receiver_graph_feature_importance.csv"

importance_df.to_csv(importance_path, index=False)

print("Feature importance saved:", importance_path)

del pipeline, train, validation
del X_train, X_val, y_train, y_val
del probabilities, predictions

gc.collect()

print("\nReceiver-only graph experiment completed.")
print("Test dataset has not been used in this experiment.")

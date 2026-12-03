
import gc
import json
import joblib
import pandas as pd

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

# Paths
DATA_DIR = Path("data/processed/model_data")
MODEL_DIR = Path("models")
REPORT_DIR = Path("reports")

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

TRAIN_FILE = DATA_DIR / "train_sampled.csv"
VALIDATION_FILE = DATA_DIR / "validation.csv"

# Load datasets
print("Loading training and validation datasets...")

train = pd.read_csv(TRAIN_FILE)
validation = pd.read_csv(VALIDATION_FILE)

print("Training rows:", len(train))
print("Validation rows:", len(validation))

# Features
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

categorical_features = ["type"]

results = {}

# Train one model at a time to reduce memory use
for model_name, features in [
    ("baseline", baseline_features),
    ("graph_enhanced", graph_features)
]:

    print(f"\n========== TRAINING {model_name.upper()} ==========")

    X_train = train[features]
    y_train = train["isFraud"]

    X_val = validation[features]
    y_val = validation["isFraud"]

    numeric_features = [
        col for col in features
        if col not in categorical_features
    ]

    preprocessing = ColumnTransformer(
        transformers=[
            (
                "numeric",
                "passthrough",
                numeric_features
            ),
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

    print("Fitting model...")

    pipeline.fit(X_train, y_train)

    print("Predicting validation probabilities...")

    probabilities = pipeline.predict_proba(X_val)[:, 1]

    # Initial diagnostic threshold only.
    # We will select a better threshold using validation data later.
    predictions = (probabilities >= 0.5).astype(int)

    metrics = {
        "average_precision": float(
            average_precision_score(y_val, probabilities)
        ),
        "roc_auc": float(
            roc_auc_score(y_val, probabilities)
        ),
        "precision_at_0.5": float(
            precision_score(
                y_val, predictions, zero_division=0
            )
        ),
        "recall_at_0.5": float(
            recall_score(
                y_val, predictions, zero_division=0
            )
        ),
        "f1_at_0.5": float(
            f1_score(
                y_val, predictions, zero_division=0
            )
        )
    }

    results[model_name] = metrics

    model_path = MODEL_DIR / f"{model_name}_temporal_rf.joblib"

    joblib.dump(pipeline, model_path)

    print("\nValidation metrics:")

    for metric, value in metrics.items():
        print(f"{metric}: {value:.6f}")

    print("Saved model:", model_path)

    # Release memory before training the next model
    del pipeline
    del classifier
    del preprocessing
    del X_train, X_val, y_train, y_val
    del probabilities, predictions

    gc.collect()

# Save comparison results
report_path = REPORT_DIR / "temporal_model_comparison.json"

with open(report_path, "w") as file:
    json.dump(results, file, indent=4)

print("\n========== MODEL COMPARISON ==========")

for name, metrics in results.items():
    print(f"\n{name.upper()}")

    for metric, value in metrics.items():
        print(f"{metric}: {value:.6f}")

print("\nComparison report:", report_path)
print("\nTraining and validation completed.")
print("The test dataset has NOT been used.")

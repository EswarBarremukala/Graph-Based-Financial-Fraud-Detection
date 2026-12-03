
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "paysim_cleaned.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ml_dataset.csv"
)

FEATURES = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest"
]

TARGET = "isFraud"

print("=" * 60)
print("MACHINE LEARNING FEATURE PREPARATION")
print("=" * 60)

# Load selected columns only
selected_columns = FEATURES + [TARGET]

df = pd.read_csv(
    DATASET_PATH,
    usecols=selected_columns
)

print("\nOriginal selected dataset shape:", df.shape)

# Check missing values
print("\nMissing values:")
print(df.isnull().sum())

# Separate features and target
X = df[FEATURES].copy()
y = df[TARGET].copy()

# Convert categorical transaction type into numerical columns
X = pd.get_dummies(
    X,
    columns=["type"],
    dtype=int
)

# Combine features and target
ml_df = X.copy()
ml_df[TARGET] = y

# Display prepared dataset information
print("\nPrepared dataset shape:", ml_df.shape)

print("\nPrepared feature columns:")
print(X.columns.tolist())

print("\nTarget distribution:")
print(y.value_counts())

print("\nTarget percentages:")
print(
    (y.value_counts(normalize=True) * 100).round(4)
)

# Save prepared dataset
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

ml_df.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\nPrepared dataset saved at:", OUTPUT_PATH)

print("\nFeature preparation completed successfully!")


import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ml_dataset.csv"
)

print("=" * 60)
print("MACHINE LEARNING TRAIN-TEST SPLIT")
print("=" * 60)

# Load prepared dataset
df = pd.read_csv(DATASET_PATH)

# Separate features and target
X = df.drop(columns=["isFraud"])
y = df["isFraud"]

print("\nOriginal dataset:", X.shape)

# Stratified 80:20 split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTRAINING DATA")
print("Features:", X_train.shape)
print("Target:", y_train.shape)

print("\nTESTING DATA")
print("Features:", X_test.shape)
print("Target:", y_test.shape)

print("\nTraining target distribution:")
print(y_train.value_counts())

print("\nTesting target distribution:")
print(y_test.value_counts())

print("\nFraud percentage in training data:")
print(round(y_train.mean() * 100, 4), "%")

print("\nFraud percentage in testing data:")
print(round(y_test.mean() * 100, 4), "%")

print("\nTrain-test split completed successfully!")

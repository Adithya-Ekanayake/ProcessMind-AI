
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "processed"

TRAIN_PATH = DATA_PATH / "train_dataset.csv"
VALIDATION_PATH = DATA_PATH / "validation_dataset.csv"
TEST_PATH = DATA_PATH / "test_dataset.csv"

TARGET = "observed_remaining_time_hours"

print("Loading training, validation and testing datasets...")

train_df = pd.read_csv(TRAIN_PATH)
validation_df = pd.read_csv(VALIDATION_PATH)
test_df = pd.read_csv(TEST_PATH)

# Separate features and target
X_train = train_df.drop(columns=[TARGET])
y_train = train_df[TARGET]

X_validation = validation_df.drop(columns=[TARGET])
y_validation = validation_df[TARGET]

X_test = test_df.drop(columns=[TARGET])
y_test = test_df[TARGET]

print("\n========== MODEL DATA PREPARATION ==========")

print("\nDataset shapes:")
print("X_train:", X_train.shape)
print("y_train:", y_train.shape)
print("X_validation:", X_validation.shape)
print("y_validation:", y_validation.shape)
print("X_test:", X_test.shape)
print("y_test:", y_test.shape)

# Check matching feature columns
assert list(X_train.columns) == list(X_validation.columns)
assert list(X_train.columns) == list(X_test.columns)

# Check missing values
assert X_train.isnull().sum().sum() == 0
assert X_validation.isnull().sum().sum() == 0
assert X_test.isnull().sum().sum() == 0

# Check numeric features
assert all(pd.api.types.is_numeric_dtype(X_train[col]) for col in X_train.columns)

print("\nNumber of features:", X_train.shape[1])

print("\nTarget statistics:")
print("Training mean:", y_train.mean())
print("Validation mean:", y_validation.mean())
print("Testing mean:", y_test.mean())

print("\nAll dataset preparation checks passed!")

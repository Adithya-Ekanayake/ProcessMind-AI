
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed"

TRAIN_PATH = DATA_DIR / "experimental_train_dataset.csv"
VALIDATION_PATH = DATA_DIR / "experimental_validation_dataset.csv"
TEST_PATH = DATA_DIR / "experimental_test_dataset.csv"

TARGET = "observed_remaining_time_hours"

print("=" * 60)
print("PREPARING EXPERIMENTAL MODEL DATA")
print("=" * 60)

# 1. Load datasets
print("\nLoading datasets...")

train_df = pd.read_csv(TRAIN_PATH)
validation_df = pd.read_csv(VALIDATION_PATH)
test_df = pd.read_csv(TEST_PATH)

# 2. Separate predictors and target
X_train = train_df.drop(columns=[TARGET])
y_train = train_df[TARGET]

X_validation = validation_df.drop(columns=[TARGET])
y_validation = validation_df[TARGET]

X_test = test_df.drop(columns=[TARGET])
y_test = test_df[TARGET]

# 3. Display shapes
print("\n========== DATASET SHAPES ==========")

print("X_train:", X_train.shape)
print("y_train:", y_train.shape)

print("X_validation:", X_validation.shape)
print("y_validation:", y_validation.shape)

print("X_test:", X_test.shape)
print("y_test:", y_test.shape)

# 4. Validate feature consistency
print("\n========== VALIDATION ==========")

if list(X_train.columns) != list(X_validation.columns):
    raise ValueError("Training and validation features do not match!")

if list(X_train.columns) != list(X_test.columns):
    raise ValueError("Training and test features do not match!")

if X_train.isnull().sum().sum() > 0:
    raise ValueError("Missing values in training features!")

if X_validation.isnull().sum().sum() > 0:
    raise ValueError("Missing values in validation features!")

if X_test.isnull().sum().sum() > 0:
    raise ValueError("Missing values in test features!")

if not (
    y_train.notnull().all()
    and y_validation.notnull().all()
    and y_test.notnull().all()
):
    raise ValueError("Missing target values detected!")

if (y_train < 0).any() or (y_validation < 0).any() or (y_test < 0).any():
    raise ValueError("Negative remaining-time targets detected!")

# 5. Check feature count
print("Number of predictor features:", len(X_train.columns))

print("\nNew waiting-time features:")

waiting_features = [
    "maximum_waiting_hours",
    "average_waiting_hours",
    "waiting_periods_over_7_days",
    "waiting_periods_over_14_days",
    "waiting_after_incomplete_files_hours",
    "waiting_after_offers_hours",
]

for feature in waiting_features:
    if feature not in X_train.columns:
        raise ValueError(f"Missing expected feature: {feature}")

    print("-", feature)

# 6. Display target statistics
print("\n========== TARGET STATISTICS ==========")

print("Training mean:", round(y_train.mean(), 2))
print("Validation mean:", round(y_validation.mean(), 2))
print("Testing mean:", round(y_test.mean(), 2))

print("\nAll experimental model data checks passed!")

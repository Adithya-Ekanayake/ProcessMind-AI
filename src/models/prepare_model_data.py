
from pathlib import Path

import pandas as pd

# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "processed"

TRAIN_PATH = DATA_PATH / "train_dataset.csv"
VALIDATION_PATH = DATA_PATH / "validation_dataset.csv"
TEST_PATH = DATA_PATH / "test_dataset.csv"

TARGET = "observed_remaining_time_hours"

print("=" * 65)
print("MODEL DATA PREPARATION")
print("=" * 65)

# --------------------------------------------------
# 2. Load datasets
# --------------------------------------------------

print("\nLoading datasets...")

train_df = pd.read_csv(TRAIN_PATH)
validation_df = pd.read_csv(VALIDATION_PATH)
test_df = pd.read_csv(TEST_PATH)

print("Training dataset:", train_df.shape)
print("Validation dataset:", validation_df.shape)
print("Testing dataset:", test_df.shape)

# --------------------------------------------------
# 3. Validate target column
# --------------------------------------------------

for name, dataset in [
    ("Training", train_df),
    ("Validation", validation_df),
    ("Testing", test_df)
]:
    if TARGET not in dataset.columns:
        raise ValueError(
            f"Target column missing from {name} dataset!"
        )

    if dataset.empty:
        raise ValueError(
            f"{name} dataset is empty!"
        )

    if dataset[TARGET].isna().any():
        raise ValueError(
            f"Missing target values in {name} dataset!"
        )

    if (dataset[TARGET] <= 0).any():
        raise ValueError(
            f"Non-positive target values in {name} dataset!"
        )

# --------------------------------------------------
# 4. Separate features and target
# --------------------------------------------------

X_train = train_df.drop(columns=[TARGET])
y_train = train_df[TARGET]

X_validation = validation_df.drop(columns=[TARGET])
y_validation = validation_df[TARGET]

X_test = test_df.drop(columns=[TARGET])
y_test = test_df[TARGET]

# --------------------------------------------------
# 5. Validate feature consistency
# --------------------------------------------------

print("\n========== FEATURE VALIDATION ==========")

if list(X_train.columns) != list(X_validation.columns):
    raise ValueError(
        "Training and validation features do not match!"
    )

if list(X_train.columns) != list(X_test.columns):
    raise ValueError(
        "Training and testing features do not match!"
    )

if X_train.shape[1] != 28:
    raise ValueError(
        f"Expected 28 features, found {X_train.shape[1]}!"
    )

# --------------------------------------------------
# 6. Check missing values
# --------------------------------------------------

for name, X in [
    ("Training", X_train),
    ("Validation", X_validation),
    ("Testing", X_test)
]:
    missing = X.isna().sum().sum()

    if missing > 0:
        raise ValueError(
            f"{missing} missing feature values in {name}!"
        )

# --------------------------------------------------
# 7. Check numeric features
# --------------------------------------------------

non_numeric = [
    column
    for column in X_train.columns
    if not pd.api.types.is_numeric_dtype(X_train[column])
]

if non_numeric:
    raise ValueError(
        f"Non-numeric features found: {non_numeric}"
    )

# Check feature data types across datasets
for column in X_train.columns:
    if X_train[column].dtype != X_validation[column].dtype:
        raise ValueError(
            f"Data type mismatch for {column} in validation!"
        )

    if X_train[column].dtype != X_test[column].dtype:
        raise ValueError(
            f"Data type mismatch for {column} in testing!"
        )

# --------------------------------------------------
# 8. Dataset summary
# --------------------------------------------------

print("\n========== MODEL DATA PREPARATION ==========")

print("\nFeature dataset shapes:")
print("X_train:", X_train.shape)
print("X_validation:", X_validation.shape)
print("X_test:", X_test.shape)

print("\nTarget dataset shapes:")
print("y_train:", y_train.shape)
print("y_validation:", y_validation.shape)
print("y_test:", y_test.shape)

print("\nNumber of predictors:", X_train.shape[1])

print("\nTarget statistics (hours):")

print(
    pd.DataFrame({
        "Training": y_train.describe(),
        "Validation": y_validation.describe(),
        "Testing": y_test.describe()
    }).round(4)
)

# --------------------------------------------------
# 9. Final verification
# --------------------------------------------------

print("\n========== FINAL CHECKS ==========")

print("Matching feature columns: Passed")
print("Numeric feature validation: Passed")
print("Missing value validation: Passed")
print("Positive target validation: Passed")
print("Feature data type validation: Passed")

print("\nAll model data preparation checks passed!")

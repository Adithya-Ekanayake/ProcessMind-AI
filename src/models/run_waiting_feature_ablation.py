
from pathlib import Path

import pandas as pd
import numpy as np
import xgboost as xgb

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "evaluation"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "observed_remaining_time_hours"

# ============================================================
# WAITING-TIME FEATURES
# ============================================================

WAITING_FEATURES = [
    "maximum_waiting_hours",
    "average_waiting_hours",
    "waiting_periods_over_7_days",
    "waiting_periods_over_14_days",
    "waiting_after_incomplete_files_hours",
    "waiting_after_offers_hours"
]

# ============================================================
# EXPERIMENT CONFIGURATION
# ============================================================

EXPERIMENTS = {
    "Model_A_All_Six": WAITING_FEATURES,

    "Model_B_Offers_Only": [
        "waiting_after_offers_hours"
    ],

    "Model_C_Offers_Maximum": [
        "waiting_after_offers_hours",
        "maximum_waiting_hours"
    ]
}

# Same parameters as the original XGBoost model.
PARAMETERS = {
    "objective": "reg:squarederror",
    "n_estimators": 500,
    "learning_rate": 0.05,
    "max_depth": 6,
    "min_child_weight": 5,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "random_state": 42,
    "n_jobs": -1,
    "tree_method": "hist",
    "eval_metric": "mae",
    "early_stopping_rounds": 30
}


def load_dataset(filename):
    return pd.read_csv(DATA_DIR / filename)


# ============================================================
# START
# ============================================================

print("=" * 65)
print("WAITING-TIME FEATURE ABLATION EXPERIMENT")
print("=" * 65)

# ============================================================
# 1. LOAD DATASETS
# ============================================================

print("\n1. Loading datasets...")

train_df = load_dataset("experimental_train_dataset.csv")
validation_df = load_dataset("experimental_validation_dataset.csv")
test_df = load_dataset("experimental_test_dataset.csv")

print("Training shape:", train_df.shape)
print("Validation shape:", validation_df.shape)
print("Testing shape:", test_df.shape)

# ============================================================
# 2. PREPARE FEATURES AND TARGETS
# ============================================================

print("\n2. Preparing model data...")

for name, dataset in [
    ("Training", train_df),
    ("Validation", validation_df),
    ("Testing", test_df)
]:
    if TARGET not in dataset.columns:
        raise ValueError(f"{TARGET} missing from {name} dataset.")

    if dataset[TARGET].isna().any():
        raise ValueError(f"Missing target values in {name} dataset.")

y_train = train_df[TARGET]
y_validation = validation_df[TARGET]
y_test = test_df[TARGET]

X_train_all = train_df.drop(columns=[TARGET])
X_validation_all = validation_df.drop(columns=[TARGET])
X_test_all = test_df.drop(columns=[TARGET])

# Ensure feature columns match across all datasets.
if not (
    list(X_train_all.columns)
    == list(X_validation_all.columns)
    == list(X_test_all.columns)
):
    raise ValueError("Feature columns do not match!")

missing_features = [
    feature
    for feature in WAITING_FEATURES
    if feature not in X_train_all.columns
]

if missing_features:
    raise ValueError(
        f"Missing waiting-time features: {missing_features}"
    )

print("Total original features:", X_train_all.shape[1])
print("Waiting-time features verified!")

# ============================================================
# 3. VERIFY TEST OBSERVATIONS
# ============================================================

print("\n3. Verifying test observations...")

original_predictions = pd.read_csv(
    DATA_DIR / "xgboost_predictions.csv"
)

if len(original_predictions) != len(y_test):
    raise ValueError(
        "Test row count does not match original model!"
    )

original_actual = np.sort(
    original_predictions[
        "actual_remaining_time_hours"
    ].to_numpy()
)

experimental_actual = np.sort(
    y_test.to_numpy()
)

if not np.allclose(
    original_actual,
    experimental_actual,
    rtol=1e-9,
    atol=1e-6
):
    raise ValueError(
        "Test target observations do not match!"
    )

print("Test observations verified!")
print("Test observations:", len(y_test))

# ============================================================
# 4. RUN ABLATION EXPERIMENTS
# ============================================================

print("\n4. Starting ablation experiments...")

results = []

for experiment_name, selected_waiting_features in EXPERIMENTS.items():

    print("\n" + "=" * 65)
    print(f"RUNNING {experiment_name}")
    print("=" * 65)

    # Remove waiting features not selected for this experiment.
    excluded_features = [
        feature
        for feature in WAITING_FEATURES
        if feature not in selected_waiting_features
    ]

    X_train = X_train_all.drop(
        columns=excluded_features
    )

    X_validation = X_validation_all.drop(
        columns=excluded_features
    )

    X_test = X_test_all.drop(
        columns=excluded_features
    )

    print("Total features:", X_train.shape[1])
    print("Selected waiting features:")

    for feature in selected_waiting_features:
        print(" -", feature)

    # --------------------------------------------------------
    # INITIALIZE MODEL
    # --------------------------------------------------------

    model = xgb.XGBRegressor(**PARAMETERS)

    print("\nTraining model...")

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_validation, y_validation)],
        verbose=False
    )

    print("Training completed!")

    # --------------------------------------------------------
    # VALIDATION AND TEST EVALUATION
    # --------------------------------------------------------

    predictions = model.predict(X_test)

    validation_predictions = model.predict(X_validation)

    validation_mae = mean_absolute_error(
        y_validation,
        validation_predictions
    )

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    r2 = r2_score(
        y_test,
        predictions
    )

    print("\n========== MODEL RESULTS ==========")

    print("Best iteration:", model.best_iteration)

    print(
        "Best validation MAE:",
        f"{model.best_score:.4f} hours"
    )

    print(
        "Validation MAE:",
        f"{validation_mae:.4f} hours"
    )

    print(
        "Test MAE:",
        f"{mae:.4f} hours"
    )

    print(
        "Test MAE:",
        f"{mae / 24:.2f} days"
    )

    print(
        "Test RMSE:",
        f"{rmse:.4f} hours"
    )

    print(
        "Test RMSE:",
        f"{rmse / 24:.2f} days"
    )

    print("Test R2:", f"{r2:.4f}")

    # --------------------------------------------------------
    # SAVE MODEL
    # --------------------------------------------------------

    model_path = (
        MODEL_DIR
        / f"{experiment_name.lower()}.json"
    )

    model.save_model(model_path)

    # --------------------------------------------------------
    # SAVE PREDICTIONS
    # --------------------------------------------------------

    prediction_df = pd.DataFrame({
        "actual_remaining_time_hours": y_test.to_numpy(),
        "predicted_remaining_time_hours": predictions
    })

    prediction_df["prediction_error_hours"] = (
        prediction_df["predicted_remaining_time_hours"]
        - prediction_df["actual_remaining_time_hours"]
    )

    prediction_df["absolute_error_hours"] = (
        prediction_df["prediction_error_hours"].abs()
    )

    prediction_path = (
        DATA_DIR
        / f"{experiment_name.lower()}_predictions.csv"
    )

    prediction_df.to_csv(
        prediction_path,
        index=False
    )

    # --------------------------------------------------------
    # COLLECT RESULTS
    # --------------------------------------------------------

    results.append({
        "model": experiment_name,
        "waiting_features": len(selected_waiting_features),
        "total_features": X_train.shape[1],
        "best_iteration": model.best_iteration,
        "validation_mae_hours": validation_mae,
        "best_validation_mae_hours": model.best_score,
        "MAE_hours": mae,
        "MAE_days": mae / 24,
        "RMSE_hours": rmse,
        "RMSE_days": rmse / 24,
        "R2": r2
    })

    print("\nSaved model:", model_path)
    print("Saved predictions:", prediction_path)

# ============================================================
# 5. COMPARE ALL EXPERIMENTS
# ============================================================

print("\n" + "=" * 65)
print("WAITING-TIME FEATURE ABLATION RESULTS")
print("=" * 65)

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="MAE_hours",
    ascending=True
)

print(
    results_df.to_string(index=False)
)

# ============================================================
# 6. SAVE RESULTS
# ============================================================

results_path = (
    OUTPUT_DIR
    / "waiting_feature_ablation_results.csv"
)

results_df.to_csv(
    results_path,
    index=False
)

print("\n========== GENERATED FILES ==========")

print("Results:", results_path)

print("\nAblation experiment completed successfully!")

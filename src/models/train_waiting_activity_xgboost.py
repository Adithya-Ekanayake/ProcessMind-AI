
from pathlib import Path

import pandas as pd
import xgboost as xgb

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
EVALUATION_DIR = PROJECT_ROOT / "reports" / "evaluation"

TRAIN_PATH = DATA_DIR / "experimental_train_dataset.csv"
VALIDATION_PATH = DATA_DIR / "experimental_validation_dataset.csv"
TEST_PATH = DATA_DIR / "experimental_test_dataset.csv"

MODEL_OUTPUT = MODEL_DIR / "waiting_activity_xgboost.json"
PREDICTIONS_OUTPUT = DATA_DIR / "waiting_activity_xgboost_predictions.csv"
METRICS_OUTPUT = EVALUATION_DIR / "waiting_activity_xgboost_metrics.csv"
IMPORTANCE_OUTPUT = EVALUATION_DIR / "waiting_activity_xgboost_feature_importance.csv"

TARGET = "observed_remaining_time_hours"

WAITING_FEATURES = [
    "waiting_after_offers_hours",
    "waiting_after_incomplete_files_hours",
    "maximum_waiting_hours",
    "average_waiting_hours",
    "waiting_periods_over_7_days",
    "waiting_periods_over_14_days",
]

print("=" * 65)
print("MODEL D - WAITING ACTIVITY XGBOOST TRAINING")
print("=" * 65)

# 1. Load datasets
print("\n1. Loading datasets...")

train_df = pd.read_csv(TRAIN_PATH)
validation_df = pd.read_csv(VALIDATION_PATH)
test_df = pd.read_csv(TEST_PATH)

print("Training shape:", train_df.shape)
print("Validation shape:", validation_df.shape)
print("Testing shape:", test_df.shape)

# 2. Separate predictors and target
print("\n2. Preparing model data...")

X_train = train_df.drop(columns=[TARGET])
y_train = train_df[TARGET]

X_validation = validation_df.drop(columns=[TARGET])
y_validation = validation_df[TARGET]

X_test = test_df.drop(columns=[TARGET])
y_test = test_df[TARGET]

# Verify matching feature columns
if list(X_train.columns) != list(X_validation.columns):
    raise ValueError("Training and validation features do not match!")

if list(X_train.columns) != list(X_test.columns):
    raise ValueError("Training and testing features do not match!")

if X_train.isnull().sum().sum() > 0:
    raise ValueError("Missing values in training predictors!")

if X_validation.isnull().sum().sum() > 0:
    raise ValueError("Missing values in validation predictors!")

if X_test.isnull().sum().sum() > 0:
    raise ValueError("Missing values in test predictors!")

missing_waiting = [
    feature for feature in WAITING_FEATURES
    if feature not in X_train.columns
]

if missing_waiting:
    raise ValueError(
        f"Missing waiting features: {missing_waiting}"
    )

print("Training predictors:", X_train.shape[1])
print("All six waiting features verified!")
print("Feature consistency verified!")

# 3. Initialize XGBoost
print("\n3. Initializing Model D...")

model = xgb.XGBRegressor(
    objective="reg:squarederror",
    n_estimators=500,
    learning_rate=0.05,
    max_depth=6,
    min_child_weight=5,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=1.0,
    random_state=42,
    n_jobs=-1,
    tree_method="hist",
    eval_metric="mae",
    early_stopping_rounds=30,
)

# 4. Train using validation set
print("\n4. Training Model D...")

model.fit(
    X_train,
    y_train,
    eval_set=[(X_validation, y_validation)],
    verbose=False,
)

print("Training completed!")

# 5. Evaluate on untouched test set
print("\n5. Evaluating on test dataset...")

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = mean_squared_error(y_test, predictions) ** 0.5
r2 = r2_score(y_test, predictions)

print("\n========== MODEL D RESULTS ==========")

print("Best iteration:", model.best_iteration)
print("Best validation MAE:", round(model.best_score, 4))

print("\nTest MAE:", round(mae, 4), "hours")
print("Test MAE:", round(mae / 24, 2), "days")

print("Test RMSE:", round(rmse, 4), "hours")
print("Test RMSE:", round(rmse / 24, 2), "days")

print("Test R2:", round(r2, 4))

# 6. Save predictions in original test-row order
print("\n6. Saving predictions...")

predictions_df = pd.DataFrame({
    "test_row_index": range(len(y_test)),
    "actual_remaining_time_hours": y_test.to_numpy(),
    "predicted_remaining_time_hours": predictions,
})

predictions_df["actual_remaining_time_days"] = (
    predictions_df["actual_remaining_time_hours"] / 24
)

predictions_df["predicted_remaining_time_days"] = (
    predictions_df["predicted_remaining_time_hours"] / 24
)

predictions_df["prediction_error_hours"] = (
    predictions_df["predicted_remaining_time_hours"]
    - predictions_df["actual_remaining_time_hours"]
)

predictions_df["absolute_error_hours"] = (
    predictions_df["prediction_error_hours"].abs()
)

predictions_df.to_csv(PREDICTIONS_OUTPUT, index=False)

# 7. Save feature importance
print("\n7. Saving feature importance...")

importance_df = pd.DataFrame({
    "feature": X_train.columns,
    "importance": model.feature_importances_,
}).sort_values("importance", ascending=False)

importance_df.to_csv(IMPORTANCE_OUTPUT, index=False)

print("\nTop 15 important features:")
print(importance_df.head(15).to_string(index=False))

# 8. Save metrics
metrics_df = pd.DataFrame([{
    "model": "Model D - Waiting Activity XGBoost",
    "features": X_train.shape[1],
    "best_iteration": model.best_iteration,
    "validation_mae_hours": float(model.best_score),
    "mae_hours": mae,
    "mae_days": mae / 24,
    "rmse_hours": rmse,
    "rmse_days": rmse / 24,
    "r2": r2,
}])

metrics_df.to_csv(METRICS_OUTPUT, index=False)

# 9. Save model
model.save_model(MODEL_OUTPUT)

print("\n========== GENERATED FILES ==========")
print(MODEL_OUTPUT)
print(PREDICTIONS_OUTPUT)
print(METRICS_OUTPUT)
print(IMPORTANCE_OUTPUT)

print("\nModel D training completed successfully!")

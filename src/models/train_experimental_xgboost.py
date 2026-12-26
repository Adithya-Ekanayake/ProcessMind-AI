
from pathlib import Path

import joblib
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

MODEL_OUTPUT = MODEL_DIR / "experimental_xgboost_remaining_time.json"
PREDICTIONS_OUTPUT = DATA_DIR / "experimental_xgboost_predictions.csv"
METRICS_OUTPUT = EVALUATION_DIR / "experimental_xgboost_metrics.csv"

TARGET = "observed_remaining_time_hours"

print("=" * 60)
print("EXPERIMENTAL XGBOOST MODEL TRAINING")
print("=" * 60)

# 1. Load datasets
print("\nLoading datasets...")

train_df = pd.read_csv(TRAIN_PATH)
validation_df = pd.read_csv(VALIDATION_PATH)
test_df = pd.read_csv(TEST_PATH)

X_train = train_df.drop(columns=[TARGET])
y_train = train_df[TARGET]

X_validation = validation_df.drop(columns=[TARGET])
y_validation = validation_df[TARGET]

X_test = test_df.drop(columns=[TARGET])
y_test = test_df[TARGET]

print("Training shape:", X_train.shape)
print("Validation shape:", X_validation.shape)
print("Testing shape:", X_test.shape)

# 2. Initialize model
print("\nInitializing experimental XGBoost model...")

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

# 3. Train using validation set
print("\nTraining model...")

model.fit(
    X_train,
    y_train,
    eval_set=[(X_validation, y_validation)],
    verbose=False,
)

print("Training completed!")

# 4. Evaluate on untouched test set
print("\nEvaluating on test dataset...")

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = mean_squared_error(y_test, predictions) ** 0.5
r2 = r2_score(y_test, predictions)

print("\n========== EXPERIMENTAL MODEL RESULTS ==========")

print("Best iteration:", model.best_iteration)
print("Best validation MAE:", round(model.best_score, 4))

print("\nTest MAE:", round(mae, 4), "hours")
print("Test MAE:", round(mae / 24, 2), "days")

print("Test RMSE:", round(rmse, 4), "hours")
print("Test RMSE:", round(rmse / 24, 2), "days")

print("Test R2:", round(r2, 4))

# 5. Save predictions
predictions_df = pd.DataFrame({
    "actual_remaining_time_hours": y_test.values,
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

predictions_df.to_csv(
    PREDICTIONS_OUTPUT,
    index=False
)

# 6. Save feature importance
importance_df = pd.DataFrame({
    "feature": X_train.columns,
    "importance": model.feature_importances_,
})

importance_df = importance_df.sort_values(
    "importance",
    ascending=False
)

importance_df.to_csv(
    EVALUATION_DIR / "experimental_xgboost_feature_importance.csv",
    index=False
)

print("\nTop 15 important features:")
print(importance_df.head(15).to_string(index=False))

# 7. Save evaluation metrics
metrics_df = pd.DataFrame([{
    "model": "Experimental XGBoost",
    "features": X_train.shape[1],
    "best_iteration": model.best_iteration,
    "validation_mae_hours": float(model.best_score),
    "mae_hours": mae,
    "mae_days": mae / 24,
    "rmse_hours": rmse,
    "rmse_days": rmse / 24,
    "r2": r2,
}])

metrics_df.to_csv(
    METRICS_OUTPUT,
    index=False
)

# 8. Save model
model.save_model(MODEL_OUTPUT)

print("\n========== GENERATED FILES ==========")
print(MODEL_OUTPUT)
print(PREDICTIONS_OUTPUT)
print(METRICS_OUTPUT)

print("\nExperimental XGBoost training completed!")

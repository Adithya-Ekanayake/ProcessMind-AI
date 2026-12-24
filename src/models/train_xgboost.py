
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "processed"
MODEL_PATH = PROJECT_ROOT / "models"
REPORT_PATH = PROJECT_ROOT / "reports" / "evaluation"

TARGET = "observed_remaining_time_hours"

print("Loading datasets...")

train_df = pd.read_csv(DATA_PATH / "train_dataset.csv")
validation_df = pd.read_csv(DATA_PATH / "validation_dataset.csv")
test_df = pd.read_csv(DATA_PATH / "test_dataset.csv")

X_train = train_df.drop(columns=[TARGET])
y_train = train_df[TARGET]

X_validation = validation_df.drop(columns=[TARGET])
y_validation = validation_df[TARGET]

X_test = test_df.drop(columns=[TARGET])
y_test = test_df[TARGET]

print("\n========== XGBOOST TRAINING ==========")

print("Training rows:", len(X_train))
print("Validation rows:", len(X_validation))
print("Testing rows:", len(X_test))
print("Features:", X_train.shape[1])

print("\nInitializing XGBoost model...")

model = XGBRegressor(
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
    early_stopping_rounds=30
)

print("\nTraining model using validation data for early stopping...")

model.fit(
    X_train,
    y_train,
    eval_set=[(X_validation, y_validation)],
    verbose=False
)

print("\nTraining completed!")

print("Best iteration:", model.best_iteration)
print("Best validation MAE:", model.best_score)

print("\nEvaluating on untouched test dataset...")

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("\n========== FINAL TEST RESULTS ==========")

print(f"MAE:  {mae:.2f} hours ({mae / 24:.2f} days)")
print(f"RMSE: {rmse:.2f} hours ({rmse / 24:.2f} days)")
print(f"R2:   {r2:.4f}")

# Feature importance
importance_df = pd.DataFrame({
    "feature": X_train.columns,
    "importance": model.feature_importances_
}).sort_values(by="importance", ascending=False)

print("\nTop 10 important features:")
print(importance_df.head(10).to_string(index=False))

# Save model
MODEL_PATH.mkdir(parents=True, exist_ok=True)
REPORT_PATH.mkdir(parents=True, exist_ok=True)

model.save_model(MODEL_PATH / "xgboost_remaining_time.json")

# Save predictions
prediction_df = pd.DataFrame({
    "actual_remaining_time_hours": y_test,
    "predicted_remaining_time_hours": predictions
})

prediction_df.to_csv(
    DATA_PATH / "xgboost_predictions.csv",
    index=False
)

# Save feature importance
importance_df.to_csv(
    REPORT_PATH / "xgboost_feature_importance.csv",
    index=False
)

print("\nModel, predictions and feature importance saved successfully!")

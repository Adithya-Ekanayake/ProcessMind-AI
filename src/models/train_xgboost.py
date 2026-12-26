
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from xgboost import XGBRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "processed"
MODEL_PATH = PROJECT_ROOT / "models"
REPORT_PATH = PROJECT_ROOT / "reports" / "evaluation"

TARGET = "observed_remaining_time_hours"

MODEL_PATH.mkdir(parents=True, exist_ok=True)
REPORT_PATH.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("XGBOOST REMAINING-TIME PREDICTION")
print("=" * 65)

# --------------------------------------------------
# 2. Load training and validation datasets
# --------------------------------------------------

print("\nLoading training and validation datasets...")

train_df = pd.read_csv(DATA_PATH / "train_dataset.csv")
validation_df = pd.read_csv(DATA_PATH / "validation_dataset.csv")

X_train = train_df.drop(columns=[TARGET])
y_train = train_df[TARGET]

X_validation = validation_df.drop(columns=[TARGET])
y_validation = validation_df[TARGET]

print("\nDataset shapes:")
print("Training:", X_train.shape)
print("Validation:", X_validation.shape)
print("Features:", X_train.shape[1])

# --------------------------------------------------
# 3. Initialize XGBoost
# --------------------------------------------------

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

# --------------------------------------------------
# 4. Train with validation-based early stopping
# --------------------------------------------------

print("\nTraining XGBoost...")
print("Using validation data for early stopping...")

model.fit(
    X_train,
    y_train,
    eval_set=[(X_validation, y_validation)],
    verbose=False
)

print("\nTraining completed!")

print("Best iteration:", model.best_iteration)
print("Best validation MAE:", model.best_score)

# --------------------------------------------------
# 5. Generate validation predictions
# --------------------------------------------------

print("\nGenerating validation predictions...")

validation_predictions = model.predict(X_validation)

# --------------------------------------------------
# 6. Evaluate validation performance
# --------------------------------------------------

mae = mean_absolute_error(
    y_validation,
    validation_predictions
)

rmse = np.sqrt(
    mean_squared_error(
        y_validation,
        validation_predictions
    )
)

r2 = r2_score(
    y_validation,
    validation_predictions
)

print("\n========== XGBOOST VALIDATION RESULTS ==========")

print(f"MAE:  {mae:.2f} hours ({mae / 24:.2f} days)")
print(f"RMSE: {rmse:.2f} hours ({rmse / 24:.2f} days)")
print(f"R2:   {r2:.4f}")

# --------------------------------------------------
# 7. Save trained model
# --------------------------------------------------

model_file = MODEL_PATH / "xgboost_remaining_time.json"

model.save_model(model_file)

print(f"\nModel saved to: {model_file}")

# --------------------------------------------------
# 8. Save validation predictions
# --------------------------------------------------

prediction_df = pd.DataFrame({
    "actual_remaining_time_hours": y_validation.to_numpy(),
    "predicted_remaining_time_hours": validation_predictions
})

prediction_file = (
    DATA_PATH / "xgboost_validation_predictions.csv"
)

prediction_df.to_csv(
    prediction_file,
    index=False
)

print(f"Validation predictions saved to: {prediction_file}")

# --------------------------------------------------
# 9. Save feature importance
# --------------------------------------------------

importance_df = pd.DataFrame({
    "feature": X_train.columns,
    "importance": model.feature_importances_
}).sort_values(
    by="importance",
    ascending=False
)

importance_file = (
    REPORT_PATH / "xgboost_feature_importance.csv"
)

importance_df.to_csv(
    importance_file,
    index=False
)

print("\nTop 10 important features:")

print(
    importance_df.head(10).to_string(index=False)
)

print(f"\nFeature importance saved to: {importance_file}")

# --------------------------------------------------
# 10. Completion
# --------------------------------------------------

print("\n" + "=" * 65)
print("XGBOOST TRAINING COMPLETED!")
print("Test dataset has NOT been used.")
print("=" * 65)

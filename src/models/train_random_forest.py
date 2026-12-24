
import pandas as pd
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports" / "evaluation"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "observed_remaining_time_hours"

# Previous baseline results
BASELINE_MAE = 230.08
BASELINE_RMSE = 276.36
BASELINE_R2 = 0.1330

# --------------------------------------------------
# 1. Load datasets
# --------------------------------------------------

print("Loading enhanced training and testing datasets...")

train_df = pd.read_csv(DATA_DIR / "train_dataset.csv")
test_df = pd.read_csv(DATA_DIR / "test_dataset.csv")

X_train = train_df.drop(columns=[TARGET])
y_train = train_df[TARGET]

X_test = test_df.drop(columns=[TARGET])
y_test = test_df[TARGET]

print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)

# --------------------------------------------------
# 2. Initialize Random Forest
# --------------------------------------------------

model = RandomForestRegressor(
    n_estimators=100,
    max_depth=15,
    min_samples_split=10,
    min_samples_leaf=4,
    random_state=42,
    n_jobs=-1
)

# --------------------------------------------------
# 3. Train model
# --------------------------------------------------

print("\nTraining enhanced Random Forest model...")

model.fit(X_train, y_train)

print("Training completed!")

# --------------------------------------------------
# 4. Generate predictions
# --------------------------------------------------

print("\nGenerating predictions...")

y_pred = model.predict(X_test)

# --------------------------------------------------
# 5. Evaluate model
# --------------------------------------------------

mae = mean_absolute_error(y_test, y_pred)

rmse = mean_squared_error(
    y_test,
    y_pred
) ** 0.5

r2 = r2_score(y_test, y_pred)

print("\n========== ENHANCED RANDOM FOREST RESULTS ==========")

print(f"MAE:  {mae:.2f} hours")
print(f"RMSE: {rmse:.2f} hours")
print(f"R2:   {r2:.4f}")

print(f"\nMAE in days:  {mae / 24:.2f}")
print(f"RMSE in days: {rmse / 24:.2f}")

# --------------------------------------------------
# 6. Compare with previous baseline
# --------------------------------------------------

mae_improvement = (
    (BASELINE_MAE - mae) / BASELINE_MAE
) * 100

rmse_improvement = (
    (BASELINE_RMSE - rmse) / BASELINE_RMSE
) * 100

print("\n========== BASELINE COMPARISON ==========")

print(f"Previous MAE: {BASELINE_MAE:.2f} hours")
print(f"New MAE:      {mae:.2f} hours")
print(f"MAE improvement: {mae_improvement:.2f}%")

print(f"\nPrevious RMSE: {BASELINE_RMSE:.2f} hours")
print(f"New RMSE:      {rmse:.2f} hours")
print(f"RMSE improvement: {rmse_improvement:.2f}%")

print(f"\nPrevious R2: {BASELINE_R2:.4f}")
print(f"New R2:      {r2:.4f}")

# --------------------------------------------------
# 7. Save trained model
# --------------------------------------------------

model_path = MODEL_DIR / "random_forest_remaining_time.pkl"

joblib.dump(model, model_path)

print(f"\nModel saved to: {model_path}")

# --------------------------------------------------
# 8. Save predictions
# --------------------------------------------------

predictions_df = pd.DataFrame({
    "actual_remaining_time_hours": y_test,
    "predicted_remaining_time_hours": y_pred
})

predictions_path = (
    DATA_DIR / "random_forest_predictions.csv"
)

predictions_df.to_csv(
    predictions_path,
    index=False
)

print(f"Predictions saved to: {predictions_path}")

# --------------------------------------------------
# 9. Save feature importance
# --------------------------------------------------

importance_df = pd.DataFrame({
    "feature": X_train.columns,
    "importance": model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="importance",
    ascending=False
)

importance_path = (
    REPORT_DIR / "random_forest_feature_importance.csv"
)

importance_df.to_csv(
    importance_path,
    index=False
)

print("\nTop 10 important features:")

print(importance_df.head(10).to_string(index=False))

print(f"\nFeature importance saved to: {importance_path}")

print("\nEnhanced Random Forest training completed!")

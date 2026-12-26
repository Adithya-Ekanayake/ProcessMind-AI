
import pandas as pd
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports" / "evaluation"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "observed_remaining_time_hours"

# --------------------------------------------------
# 2. Load training and validation datasets
# --------------------------------------------------

print("=" * 65)
print("RANDOM FOREST BASELINE MODEL")
print("=" * 65)

print("\nLoading training and validation datasets...")

train_df = pd.read_csv(DATA_DIR / "train_dataset.csv")
validation_df = pd.read_csv(DATA_DIR / "validation_dataset.csv")

X_train = train_df.drop(columns=[TARGET])
y_train = train_df[TARGET]

X_validation = validation_df.drop(columns=[TARGET])
y_validation = validation_df[TARGET]

print("\nDataset shapes:")
print("Training features:", X_train.shape)
print("Validation features:", X_validation.shape)

# --------------------------------------------------
# 3. Initialize Random Forest
# --------------------------------------------------

print("\nInitializing Random Forest...")

model = RandomForestRegressor(
    n_estimators=100,
    max_depth=15,
    min_samples_split=10,
    min_samples_leaf=4,
    random_state=42,
    n_jobs=-1
)

# --------------------------------------------------
# 4. Train model
# --------------------------------------------------

print("\nTraining Random Forest model...")

model.fit(X_train, y_train)

print("Training completed!")

# --------------------------------------------------
# 5. Generate validation predictions
# --------------------------------------------------

print("\nGenerating validation predictions...")

y_pred = model.predict(X_validation)

# --------------------------------------------------
# 6. Evaluate model
# --------------------------------------------------

mae = mean_absolute_error(y_validation, y_pred)

rmse = mean_squared_error(
    y_validation,
    y_pred
) ** 0.5

r2 = r2_score(y_validation, y_pred)

print("\n========== RANDOM FOREST VALIDATION RESULTS ==========")

print(f"MAE:  {mae:.2f} hours")
print(f"RMSE: {rmse:.2f} hours")
print(f"R2:   {r2:.4f}")

print(f"\nMAE in days:  {mae / 24:.2f}")
print(f"RMSE in days: {rmse / 24:.2f}")

# --------------------------------------------------
# 7. Save trained model
# --------------------------------------------------

model_path = MODEL_DIR / "random_forest_remaining_time.pkl"

joblib.dump(model, model_path)

print(f"\nModel saved to: {model_path}")

# --------------------------------------------------
# 8. Save validation predictions
# --------------------------------------------------

predictions_df = pd.DataFrame({
    "actual_remaining_time_hours": y_validation.to_numpy(),
    "predicted_remaining_time_hours": y_pred
})

predictions_path = (
    DATA_DIR / "random_forest_validation_predictions.csv"
)

predictions_df.to_csv(
    predictions_path,
    index=False
)

print(f"Validation predictions saved to: {predictions_path}")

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

print(
    importance_df.head(10).to_string(index=False)
)

print(f"\nFeature importance saved to: {importance_path}")

# --------------------------------------------------
# 10. Completion
# --------------------------------------------------

print("\n" + "=" * 65)
print("RANDOM FOREST BASELINE TRAINING COMPLETED!")
print("=" * 65)

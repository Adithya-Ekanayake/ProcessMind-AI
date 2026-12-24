
import pandas as pd
import joblib

from pathlib import Path

MODEL_PATH = Path("models/random_forest_remaining_time.pkl")
DATA_PATH = Path("data/processed/train_dataset.csv")
REPORT_DIR = Path("reports/evaluation")

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Load trained model and training data
model = joblib.load(MODEL_PATH)
train_df = pd.read_csv(DATA_PATH)

TARGET = "observed_remaining_time_hours"

X_train = train_df.drop(columns=[TARGET])

# Extract feature importance
importance_df = pd.DataFrame({
    "feature": X_train.columns,
    "importance": model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="importance",
    ascending=False
)

# Display results
print("========== FEATURE IMPORTANCE ==========")

print(importance_df.to_string(index=False))

# Save results
importance_df.to_csv(
    REPORT_DIR / "random_forest_feature_importance.csv",
    index=False
)

print("\nFeature importance saved!")

print("\nTop 10 features:")
print(importance_df.head(10).to_string(index=False))

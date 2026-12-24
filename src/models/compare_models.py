
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "processed"
REPORT_PATH = PROJECT_ROOT / "reports" / "evaluation"

TARGET = "observed_remaining_time_hours"

print("Loading test predictions...")

rf_df = pd.read_csv(DATA_PATH / "random_forest_predictions.csv")
xgb_df = pd.read_csv(DATA_PATH / "xgboost_predictions.csv")

# Calculate metrics from saved test predictions
def calculate_metrics(df, model_name):

    actual = df["actual_remaining_time_hours"]
    predicted = df["predicted_remaining_time_hours"]

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    r2 = r2_score(actual, predicted)

    return {
        "Model": model_name,
        "MAE (Hours)": mae,
        "MAE (Days)": mae / 24,
        "RMSE (Hours)": rmse,
        "RMSE (Days)": rmse / 24,
        "R2 Score": r2
    }


results = [
    calculate_metrics(rf_df, "Random Forest"),
    calculate_metrics(xgb_df, "XGBoost")
]

comparison_df = pd.DataFrame(results)

print("\n========== MODEL COMPARISON ==========")
print(comparison_df.round(4).to_string(index=False))

# Save comparison report
REPORT_PATH.mkdir(parents=True, exist_ok=True)

output_path = REPORT_PATH / "model_comparison.csv"

comparison_df.to_csv(output_path, index=False)

print("\nModel comparison report saved:")
print(output_path)

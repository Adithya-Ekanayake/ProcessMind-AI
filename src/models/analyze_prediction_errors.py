
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

PREDICTIONS_PATH = (
    PROJECT_ROOT / "data" / "processed" / "xgboost_predictions.csv"
)

EVALUATION_DIR = PROJECT_ROOT / "reports" / "evaluation"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("XGBOOST PREDICTION ERROR ANALYSIS")
print("=" * 60)

# 1. Load predictions
print("\nLoading test predictions...")

df = pd.read_csv(PREDICTIONS_PATH)

required_columns = [
    "actual_remaining_time_hours",
    "predicted_remaining_time_hours",
]

if not all(column in df.columns for column in required_columns):
    raise ValueError("Required prediction columns are missing.")

df = df[required_columns].copy()

# 2. Calculate prediction errors
df["prediction_error"] = (
    df["predicted_remaining_time_hours"]
    - df["actual_remaining_time_hours"]
)

df["absolute_error"] = df["prediction_error"].abs()

df["squared_error"] = df["prediction_error"] ** 2

df["actual_remaining_time_days"] = (
    df["actual_remaining_time_hours"] / 24
)

df["predicted_remaining_time_days"] = (
    df["predicted_remaining_time_hours"] / 24
)

# 3. Overall error analysis
mae = df["absolute_error"].mean()
rmse = np.sqrt(df["squared_error"].mean())
mean_error = df["prediction_error"].mean()

overestimated = (df["prediction_error"] > 0).sum()
underestimated = (df["prediction_error"] < 0).sum()
exact = (df["prediction_error"] == 0).sum()

print("\n1. OVERALL PERFORMANCE")
print("-" * 40)
print(f"Test observations: {len(df):,}")
print(f"MAE: {mae:.2f} hours ({mae / 24:.2f} days)")
print(f"RMSE: {rmse:.2f} hours ({rmse / 24:.2f} days)")
print(f"Mean prediction error: {mean_error:.2f} hours")
print(f"Overestimated predictions: {overestimated:,}")
print(f"Underestimated predictions: {underestimated:,}")
print(f"Exact predictions: {exact:,}")

# Save overall summary
summary = pd.DataFrame({
    "metric": [
        "Test observations",
        "MAE (hours)",
        "MAE (days)",
        "RMSE (hours)",
        "RMSE (days)",
        "Mean prediction error (hours)",
        "Overestimated predictions",
        "Underestimated predictions",
        "Exact predictions",
    ],
    "value": [
        len(df),
        mae,
        mae / 24,
        rmse,
        rmse / 24,
        mean_error,
        overestimated,
        underestimated,
        exact,
    ],
})

summary.to_csv(
    EVALUATION_DIR / "prediction_error_summary.csv",
    index=False,
)

# 4. Analyze errors by actual remaining-time range
print("\n2. PERFORMANCE BY REMAINING-TIME RANGE")
print("-" * 40)

bins = [-np.inf, 168, 336, 720, np.inf]
labels = ["0-7 days", "7-14 days", "14-30 days", "30+ days"]

df["actual_time_range"] = pd.cut(
    df["actual_remaining_time_hours"],
    bins=bins,
    labels=labels,
    right=True,
)

range_analysis = (
    df.groupby("actual_time_range", observed=False)
    .agg(
        observations=("absolute_error", "count"),
        MAE_hours=("absolute_error", "mean"),
        RMSE_hours=("squared_error", lambda x: np.sqrt(x.mean())),
        mean_error_hours=("prediction_error", "mean"),
    )
    .reset_index()
)

range_analysis["MAE_days"] = range_analysis["MAE_hours"] / 24
range_analysis["RMSE_days"] = range_analysis["RMSE_hours"] / 24

print(range_analysis.to_string(index=False))

range_analysis.to_csv(
    EVALUATION_DIR / "prediction_error_by_range.csv",
    index=False,
)

# 5. Prediction error distribution
print("\n3. PREDICTION ERROR DISTRIBUTION")
print("-" * 40)

print(df["prediction_error"].describe())

plt.figure(figsize=(10, 6))
plt.hist(df["prediction_error"] / 24, bins=50)
plt.axvline(0, linestyle="--")
plt.title("XGBoost Prediction Error Distribution")
plt.xlabel("Prediction Error (Days)")
plt.ylabel("Number of Predictions")
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "xgboost_prediction_error_distribution.png",
    dpi=300,
)

plt.close()

# 6. Actual vs predicted remaining time
plt.figure(figsize=(9, 7))

plt.scatter(
    df["actual_remaining_time_days"],
    df["predicted_remaining_time_days"],
    alpha=0.3,
)

max_value = max(
    df["actual_remaining_time_days"].max(),
    df["predicted_remaining_time_days"].max(),
)

plt.plot(
    [0, max_value],
    [0, max_value],
    linestyle="--",
)

plt.title("Actual vs Predicted Remaining Time")
plt.xlabel("Actual Remaining Time (Days)")
plt.ylabel("Predicted Remaining Time (Days)")
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "xgboost_actual_vs_predicted.png",
    dpi=300,
)

plt.close()

# 7. MAE by remaining-time range
plt.figure(figsize=(9, 6))

plt.bar(
    range_analysis["actual_time_range"].astype(str),
    range_analysis["MAE_days"],
)

plt.title("Prediction MAE by Actual Remaining-Time Range")
plt.xlabel("Actual Remaining-Time Range")
plt.ylabel("Mean Absolute Error (Days)")
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "xgboost_mae_by_time_range.png",
    dpi=300,
)

plt.close()

# 8. Save detailed error records
df.to_csv(
    EVALUATION_DIR / "detailed_prediction_errors.csv",
    index=False,
)

print("\n4. GENERATED FILES")
print("-" * 40)
print("reports/evaluation/prediction_error_summary.csv")
print("reports/evaluation/prediction_error_by_range.csv")
print("reports/evaluation/detailed_prediction_errors.csv")
print("reports/figures/xgboost_prediction_error_distribution.png")
print("reports/figures/xgboost_actual_vs_predicted.png")
print("reports/figures/xgboost_mae_by_time_range.png")

print("\nPrediction error analysis completed successfully!")

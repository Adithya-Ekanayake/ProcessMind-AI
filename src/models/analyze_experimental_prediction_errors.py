
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PREDICTION_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "experimental_xgboost_predictions.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "reports" / "evaluation"
FIGURE_DIR = PROJECT_ROOT / "reports" / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("EXPERIMENTAL XGBOOST PREDICTION ERROR ANALYSIS")
print("=" * 60)

print("\nLoading experimental predictions...")

df = pd.read_csv(PREDICTION_PATH)

print("Total predictions:", len(df))

# --------------------------------------------------
# 1. ERROR ANALYSIS
# --------------------------------------------------

print("\n1. OVERALL ERROR ANALYSIS")
print("-" * 50)

df["prediction_error_hours"] = (
    df["predicted_remaining_time_hours"]
    - df["actual_remaining_time_hours"]
)

df["absolute_error_hours"] = (
    df["prediction_error_hours"].abs()
)

df["prediction_error_days"] = (
    df["prediction_error_hours"] / 24
)

print("MAE:", round(df["absolute_error_hours"].mean(), 2), "hours")
print("RMSE:", round(np.sqrt(
    (df["prediction_error_hours"] ** 2).mean()
), 2), "hours")

print(
    "Mean error:",
    round(df["prediction_error_hours"].mean(), 2),
    "hours"
)

overestimated = (
    df["prediction_error_hours"] > 0
).sum()

underestimated = (
    df["prediction_error_hours"] < 0
).sum()

print("Overestimated predictions:", f"{overestimated:,}")
print("Underestimated predictions:", f"{underestimated:,}")

# --------------------------------------------------
# 2. ERROR DISTRIBUTION
# --------------------------------------------------

print("\n2. ERROR DISTRIBUTION")
print("-" * 50)

print(
    df["prediction_error_hours"]
    .describe()
    .round(2)
)

error_summary = df[
    [
        "prediction_error_hours",
        "absolute_error_hours",
        "prediction_error_days"
    ]
].describe()

error_summary.to_csv(
    OUTPUT_DIR / "experimental_prediction_error_summary.csv"
)

# --------------------------------------------------
# 3. PERFORMANCE BY REMAINING TIME
# --------------------------------------------------

print("\n3. PERFORMANCE BY REMAINING TIME")
print("-" * 50)

bins = [0, 168, 336, 720, float("inf")]

labels = [
    "0-7 days",
    "7-14 days",
    "14-30 days",
    "30+ days"
]

df["remaining_time_range"] = pd.cut(
    df["actual_remaining_time_hours"],
    bins=bins,
    labels=labels,
    include_lowest=True
)

range_summary = df.groupby(
    "remaining_time_range",
    observed=False
).agg(
    observations=("actual_remaining_time_hours", "count"),
    MAE_hours=("absolute_error_hours", "mean"),
    RMSE_hours=(
        "prediction_error_hours",
        lambda x: np.sqrt(np.mean(x ** 2))
    ),
    mean_error_hours=("prediction_error_hours", "mean")
).reset_index()

range_summary["MAE_days"] = (
    range_summary["MAE_hours"] / 24
)

range_summary["RMSE_days"] = (
    range_summary["RMSE_hours"] / 24
)

range_summary["mean_error_days"] = (
    range_summary["mean_error_hours"] / 24
)

print(range_summary.round(2).to_string(index=False))

range_summary.to_csv(
    OUTPUT_DIR / "experimental_prediction_error_by_range.csv",
    index=False
)

# --------------------------------------------------
# 4. PREDICTION ERROR DISTRIBUTION PLOT
# --------------------------------------------------

print("\n4. GENERATING VISUALIZATIONS")
print("-" * 50)

plt.figure(figsize=(10, 6))

plt.hist(
    df["prediction_error_hours"],
    bins=50,
    edgecolor="black"
)

plt.axvline(
    0,
    linestyle="--",
    linewidth=2,
    label="Perfect prediction"
)

plt.title("Experimental XGBoost Prediction Error Distribution")
plt.xlabel("Prediction Error (Hours)")
plt.ylabel("Number of Predictions")
plt.legend()
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "experimental_xgboost_error_distribution.png",
    dpi=300
)

plt.close()

# --------------------------------------------------
# 5. ACTUAL VS PREDICTED
# --------------------------------------------------

plt.figure(figsize=(9, 7))

plt.scatter(
    df["actual_remaining_time_hours"],
    df["predicted_remaining_time_hours"],
    alpha=0.25
)

maximum = max(
    df["actual_remaining_time_hours"].max(),
    df["predicted_remaining_time_hours"].max()
)

plt.plot(
    [0, maximum],
    [0, maximum],
    linestyle="--",
    linewidth=2,
    label="Perfect prediction"
)

plt.title("Experimental XGBoost: Actual vs Predicted")
plt.xlabel("Actual Remaining Time (Hours)")
plt.ylabel("Predicted Remaining Time (Hours)")
plt.legend()
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "experimental_xgboost_actual_vs_predicted.png",
    dpi=300
)

plt.close()

# --------------------------------------------------
# 6. MAE BY REMAINING TIME RANGE
# --------------------------------------------------

plt.figure(figsize=(9, 6))

plt.bar(
    range_summary["remaining_time_range"].astype(str),
    range_summary["MAE_days"]
)

plt.title("Experimental XGBoost MAE by Remaining Time")
plt.xlabel("Actual Remaining Time")
plt.ylabel("MAE (Days)")
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "experimental_xgboost_mae_by_range.png",
    dpi=300
)

plt.close()

# --------------------------------------------------
# 7. SAVE DETAILED ERRORS
# --------------------------------------------------

df.to_csv(
    OUTPUT_DIR / "experimental_detailed_prediction_errors.csv",
    index=False
)

print("\n========== GENERATED FILES ==========")

print(
    OUTPUT_DIR / "experimental_prediction_error_summary.csv"
)

print(
    OUTPUT_DIR / "experimental_prediction_error_by_range.csv"
)

print(
    OUTPUT_DIR / "experimental_detailed_prediction_errors.csv"
)

print(
    FIGURE_DIR / "experimental_xgboost_error_distribution.png"
)

print(
    FIGURE_DIR / "experimental_xgboost_actual_vs_predicted.png"
)

print(
    FIGURE_DIR / "experimental_xgboost_mae_by_range.png"
)

print("\nExperimental prediction error analysis completed!")

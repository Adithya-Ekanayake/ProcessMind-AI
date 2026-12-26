
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]

ORIGINAL_PATH = PROJECT_ROOT / "data/processed/xgboost_predictions.csv"
EXPERIMENTAL_PATH = PROJECT_ROOT / "data/processed/experimental_xgboost_predictions.csv"

OUTPUT_PATH = PROJECT_ROOT / "reports/evaluation/xgboost_experimental_comparison.csv"

print("=" * 60)
print("ORIGINAL VS EXPERIMENTAL XGBOOST COMPARISON")
print("=" * 60)

original = pd.read_csv(ORIGINAL_PATH)
experimental = pd.read_csv(EXPERIMENTAL_PATH)

# Align repeated actual target values using occurrence numbers.
original["occurrence"] = original.groupby(
    "actual_remaining_time_hours"
).cumcount()

experimental["occurrence"] = experimental.groupby(
    "actual_remaining_time_hours"
).cumcount()

aligned = original.merge(
    experimental,
    on=["actual_remaining_time_hours", "occurrence"],
    suffixes=("_original", "_experimental"),
    validate="one_to_one"
)

if len(aligned) != len(original):
    raise ValueError("Could not align all test observations.")

print("\nTest observations successfully aligned:", len(aligned))

actual = aligned["actual_remaining_time_hours"]

original_error = (
    aligned["predicted_remaining_time_hours_original"] - actual
)

experimental_error = (
    aligned["predicted_remaining_time_hours_experimental"] - actual
)


def calculate_metrics(error):
    return {
        "MAE_hours": np.mean(np.abs(error)),
        "RMSE_hours": np.sqrt(np.mean(error ** 2)),
        "Mean_Error_hours": np.mean(error),
        "R2": 1 - (
            np.sum(error ** 2)
            / np.sum((actual - actual.mean()) ** 2)
        )
    }


original_metrics = calculate_metrics(original_error)
experimental_metrics = calculate_metrics(experimental_error)

comparison = pd.DataFrame([
    {"Model": "Original XGBoost", **original_metrics},
    {"Model": "Experimental XGBoost", **experimental_metrics}
])

print("\n========== MODEL PERFORMANCE ==========")
print(comparison.to_string(index=False))

print("\n========== IMPROVEMENT ==========")

for metric in ["MAE_hours", "RMSE_hours"]:
    old = original_metrics[metric]
    new = experimental_metrics[metric]
    improvement = (old - new) / old * 100

    print(f"{metric}: {improvement:.4f}%")

print(
    "R2 change:",
    f"{experimental_metrics['R2'] - original_metrics['R2']:+.6f}"
)

improved = np.abs(experimental_error) < np.abs(original_error)
worsened = np.abs(experimental_error) > np.abs(original_error)
unchanged = np.abs(experimental_error) == np.abs(original_error)

print("\n========== INDIVIDUAL PREDICTIONS ==========")
print(f"Improved: {improved.sum():,}")
print(f"Worsened: {worsened.sum():,}")
print(f"Unchanged: {unchanged.sum():,}")

comparison.to_csv(OUTPUT_PATH, index=False)

print("\nComparison saved:")
print(OUTPUT_PATH)

print("\nComparison completed successfully!")

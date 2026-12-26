
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PREDICTIONS_PATH = (
    PROJECT_ROOT / "data" / "processed" / "xgboost_predictions.csv"
)

ERRORS_PATH = (
    PROJECT_ROOT / "reports" / "evaluation" / "detailed_prediction_errors.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "reports" / "evaluation" / "worst_predictions.csv"
)

print("=" * 60)
print("ANALYSIS OF WORST XGBOOST PREDICTIONS")
print("=" * 60)

# 1. Load prediction and error datasets
print("\nLoading prediction datasets...")

predictions = pd.read_csv(PREDICTIONS_PATH)
errors = pd.read_csv(ERRORS_PATH)

# 2. Select the 20 largest absolute errors
worst_predictions = (
    errors.nlargest(20, "absolute_error")
    .copy()
    .reset_index(drop=True)
)

# 3. Calculate additional information
worst_predictions["actual_remaining_time_days"] = (
    worst_predictions["actual_remaining_time_hours"] / 24
)

worst_predictions["predicted_remaining_time_days"] = (
    worst_predictions["predicted_remaining_time_hours"] / 24
)

worst_predictions["absolute_error_days"] = (
    worst_predictions["absolute_error"] / 24
)

worst_predictions["error_direction"] = worst_predictions[
    "prediction_error"
].apply(
    lambda error: (
        "Overestimated" if error > 0 else "Underestimated"
    )
)

# 4. Display worst predictions
print("\n1. TOP 20 LARGEST PREDICTION ERRORS")
print("-" * 60)

display_columns = [
    "actual_remaining_time_days",
    "predicted_remaining_time_days",
    "absolute_error_days",
    "error_direction",
]

print(
    worst_predictions[display_columns].to_string(
        index=True,
        float_format=lambda x: f"{x:.2f}",
    )
)

# 5. Analyze error direction
print("\n2. ERROR DIRECTION")
print("-" * 60)

print(
    worst_predictions["error_direction"]
    .value_counts()
    .to_string()
)

# 6. Summary statistics
print("\n3. WORST 20 ERROR SUMMARY")
print("-" * 60)

print(
    f"Average absolute error: "
    f"{worst_predictions['absolute_error_days'].mean():.2f} days"
)

print(
    f"Largest absolute error: "
    f"{worst_predictions['absolute_error_days'].max():.2f} days"
)

print(
    f"Smallest absolute error among top 20: "
    f"{worst_predictions['absolute_error_days'].min():.2f} days"
)

# 7. Save results
worst_predictions.to_csv(OUTPUT_PATH, index=False)

print("\n4. OUTPUT FILE")
print("-" * 60)
print("reports/evaluation/worst_predictions.csv")

print("\nWorst prediction analysis completed successfully!")

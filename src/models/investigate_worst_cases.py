
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
EVALUATION_DIR = PROJECT_ROOT / "reports" / "evaluation"

print("=" * 60)
print("INVESTIGATING WORST PREDICTION CASES")
print("=" * 60)

# 1. Load datasets
print("\nLoading datasets...")

worst = pd.read_csv(
    EVALUATION_DIR / "worst_predictions.csv"
)

features = pd.read_csv(
    DATA_DIR / "process_features.csv",
    usecols=["case_id", "prefix_length"]
)

targets = pd.read_csv(
    DATA_DIR / "remaining_time_dataset.csv",
    usecols=["case_id", "prefix_length"]
)

case_df = pd.read_csv(
    DATA_DIR / "case_level_dataset.csv",
    usecols=[
        "case:concept:name",
        "start_time",
        "total_events"
    ]
).rename(
    columns={"case:concept:name": "case_id"}
)

test_df = pd.read_csv(
    DATA_DIR / "test_dataset.csv"
)

predictions = pd.read_csv(
    DATA_DIR / "xgboost_predictions.csv"
)

# 2. Reconstruct modeling row metadata
keys = features.merge(
    targets,
    on=["case_id", "prefix_length"],
    how="inner",
    validate="one_to_one",
    sort=False
)

keys = keys.merge(
    case_df[["case_id", "total_events"]],
    on="case_id",
    how="left",
    validate="many_to_one",
    sort=False
)

keys = keys[
    keys["total_events"] > keys["prefix_length"]
].copy()

# 3. Reconstruct chronological test case membership
case_df["start_time"] = pd.to_datetime(
    case_df["start_time"],
    utc=True
)

case_order = (
    case_df[["case_id", "start_time"]]
    .drop_duplicates()
    .sort_values(["start_time", "case_id"])
    .reset_index(drop=True)
)

split_index = int(len(case_order) * 0.80)

test_cases = set(
    case_order.iloc[split_index:]["case_id"]
)

# Filter metadata to test cases BEFORE checking row counts
test_metadata = keys[
    keys["case_id"].isin(test_cases)
].reset_index(drop=True)

# 4. Validate row counts and ordering
print("\nValidating reconstructed test metadata...")

print("Reconstructed test rows:", len(test_metadata))
print("Actual test rows:", len(test_df))
print("Prediction rows:", len(predictions))

if len(test_metadata) != len(test_df):
    raise ValueError("Test metadata row count mismatch.")

if len(predictions) != len(test_df):
    raise ValueError("Prediction row count mismatch.")

if not test_metadata["prefix_length"].equals(
    test_df["prefix_length"]
):
    raise ValueError("Test prefix ordering mismatch.")

print("Test metadata alignment verified!")

# 5. Attach predictions
test_metadata["actual_remaining_time_hours"] = (
    predictions["actual_remaining_time_hours"].to_numpy()
)

test_metadata["predicted_remaining_time_hours"] = (
    predictions["predicted_remaining_time_hours"].to_numpy()
)

test_metadata["prediction_error"] = (
    test_metadata["predicted_remaining_time_hours"]
    - test_metadata["actual_remaining_time_hours"]
)

test_metadata["absolute_error"] = (
    test_metadata["prediction_error"].abs()
)

# 6. Attach case start times
test_metadata = test_metadata.merge(
    case_df[["case_id", "start_time"]],
    on="case_id",
    how="left",
    validate="many_to_one",
    sort=False
)

# 7. Identify the 20 largest errors using original test predictions
worst = (
    test_metadata.nlargest(20, "absolute_error")
    .copy()
    .reset_index(drop=True)
)

worst["actual_remaining_time_days"] = (
    worst["actual_remaining_time_hours"] / 24
)

worst["predicted_remaining_time_days"] = (
    worst["predicted_remaining_time_hours"] / 24
)

worst["absolute_error_days"] = (
    worst["absolute_error"] / 24
)

# 8. Display worst predictions
print("\n1. TOP 20 WORST PREDICTIONS")
print("-" * 60)

columns = [
    "case_id",
    "prefix_length",
    "total_events",
    "actual_remaining_time_days",
    "predicted_remaining_time_days",
    "absolute_error_days",
]

print(
    worst[columns].to_string(
        index=False,
        float_format=lambda x: f"{x:.2f}"
    )
)

# 9. Unique case analysis
print("\n2. UNIQUE CASE ANALYSIS")
print("-" * 60)

print("Worst prediction observations:", len(worst))
print("Unique cases:", worst["case_id"].nunique())
print(
    "Repeated case observations:",
    len(worst) - worst["case_id"].nunique()
)

# 10. Error by prefix length
print("\n3. ERROR BY PREFIX LENGTH")
print("-" * 60)

prefix_analysis = (
    worst.groupby("prefix_length")
    .agg(
        observations=("case_id", "count"),
        unique_cases=("case_id", "nunique"),
        average_error_days=("absolute_error_days", "mean"),
    )
    .reset_index()
)

print(prefix_analysis.to_string(index=False))

# 11. Case-level summary across all test observations
print("\n4. CASE-LEVEL SUMMARY")
print("-" * 60)

case_summary = (
    test_metadata.groupby("case_id")
    .agg(
        prediction_count=("absolute_error", "count"),
        average_absolute_error=("absolute_error", "mean"),
        maximum_absolute_error=("absolute_error", "max"),
        total_events=("total_events", "first"),
    )
    .reset_index()
)

case_summary["average_absolute_error_days"] = (
    case_summary["average_absolute_error"] / 24
)

case_summary["maximum_absolute_error_days"] = (
    case_summary["maximum_absolute_error"] / 24
)

worst_cases = case_summary.nlargest(
    20,
    "maximum_absolute_error"
)

print(
    worst_cases[
        [
            "case_id",
            "prediction_count",
            "total_events",
            "average_absolute_error_days",
            "maximum_absolute_error_days",
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.2f}"
    )
)

# 12. Save results
worst.to_csv(
    EVALUATION_DIR / "worst_predictions_with_cases.csv",
    index=False
)

prefix_analysis.to_csv(
    EVALUATION_DIR / "worst_prediction_prefix_analysis.csv",
    index=False
)

worst_cases.to_csv(
    EVALUATION_DIR / "worst_case_summary.csv",
    index=False
)

print("\n5. GENERATED FILES")
print("-" * 60)
print("worst_predictions_with_cases.csv")
print("worst_prediction_prefix_analysis.csv")
print("worst_case_summary.csv")

print("\nInvestigation completed successfully!")

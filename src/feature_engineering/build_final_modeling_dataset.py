
from pathlib import Path

import pandas as pd

# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURE_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "process_features.csv"
)

TARGET_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "remaining_time_dataset.csv"
)

CASE_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "case_level_dataset.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "final_modeling_dataset.csv"
)

EXPECTED_PREFIX_LENGTHS = {
    3, 5, 10, 15, 20, 25, 30, 35, 40
}

print("=" * 65)
print("FINAL MODELING DATASET GENERATION")
print("=" * 65)

# --------------------------------------------------
# 2. Load datasets
# --------------------------------------------------

print("\nLoading datasets...")

features = pd.read_csv(FEATURE_PATH)

targets = pd.read_csv(TARGET_PATH)

cases = pd.read_csv(
    CASE_PATH,
    usecols=[
        "case:concept:name",
        "total_events"
    ]
)

print("Process features:", features.shape)
print("Remaining-time targets:", targets.shape)
print("Case records:", cases.shape)

# --------------------------------------------------
# 3. Validate source datasets
# --------------------------------------------------

print("\nValidating source datasets...")

if features.duplicated(
    subset=["case_id", "prefix_length"]
).any():
    raise ValueError("Duplicate feature records found!")

if targets.duplicated(
    subset=["case_id", "prefix_length"]
).any():
    raise ValueError("Duplicate target records found!")

if targets["observed_remaining_time_hours"].isna().any():
    raise ValueError("Missing target values found!")

# --------------------------------------------------
# 4. Prepare target dataset
# --------------------------------------------------

targets = targets[
    [
        "case_id",
        "prefix_length",
        "observed_remaining_time_hours"
    ]
].copy()

# --------------------------------------------------
# 5. Merge features with targets
# --------------------------------------------------

print("\nMatching features with remaining-time targets...")

df = features.merge(
    targets,
    on=["case_id", "prefix_length"],
    how="inner",
    validate="one_to_one"
)

print("Matched records:", len(df))

if len(df) != len(features):
    raise ValueError(
        "Some feature records did not match target records!"
    )

# --------------------------------------------------
# 6. Add case event counts
# --------------------------------------------------

cases = cases.rename(
    columns={
        "case:concept:name": "case_id"
    }
)

df = df.merge(
    cases,
    on="case_id",
    how="left",
    validate="many_to_one"
)

if df["total_events"].isna().any():
    raise ValueError("Some cases have no matching event counts!")

# --------------------------------------------------
# 7. Calculate remaining events
# --------------------------------------------------

df["remaining_events"] = (
    df["total_events"] - df["prefix_length"]
)

# Remove prefixes with no future events
before_filtering = len(df)

df = df[
    df["remaining_events"] > 0
].copy()

print(
    "Records removed (no future events):",
    before_filtering - len(df)
)

# Remove zero remaining-time targets
before_zero_filtering = len(df)

df = df[
    df["observed_remaining_time_hours"] > 0
].copy()

print(
    "Records removed (zero remaining time):",
    before_zero_filtering - len(df)
)

# --------------------------------------------------
# 8. Remove unnecessary and leakage-related columns
# --------------------------------------------------

excluded_columns = [
    "case_id",
    "current_activity",
    "total_events",
    "remaining_events",
    "activity_transitions"
]

outcome_columns = [
    "activity_A_Accepted",
    "activity_A_Cancelled",
    "activity_A_Denied",
    "activity_A_Pending"
]

df = df.drop(
    columns=excluded_columns + outcome_columns,
    errors="ignore"
)

# --------------------------------------------------
# 9. Validate final modeling dataset
# --------------------------------------------------

print("\n========== FINAL DATASET VALIDATION ==========")

print("\nDataset shape:", df.shape)

print("Missing values:", df.isna().sum().sum())

print("Duplicate rows:", df.duplicated().sum())

print(
    "Zero remaining-time targets:",
    (df["observed_remaining_time_hours"] == 0).sum()
)

print(
    "Negative remaining-time targets:",
    (df["observed_remaining_time_hours"] < 0).sum()
)

print("\nPrefix distribution:")

print(
    df["prefix_length"]
    .value_counts()
    .sort_index()
)

actual_prefix_lengths = set(
    df["prefix_length"].unique()
)

if not actual_prefix_lengths.issubset(
    EXPECTED_PREFIX_LENGTHS
):
    raise ValueError(
        f"Unexpected prefix lengths: {actual_prefix_lengths}"
    )

if df.isna().any().any():
    raise ValueError("Missing values found in final dataset!")

if df.duplicated().any():
    raise ValueError("Duplicate rows found in final dataset!")

if (df["observed_remaining_time_hours"] <= 0).any():
    raise ValueError("Non-positive targets remain!")

# --------------------------------------------------
# 10. Display target statistics
# --------------------------------------------------

print("\nRemaining-time target statistics:")

print(
    df["observed_remaining_time_hours"]
    .describe()
    .round(4)
)

# --------------------------------------------------
# 11. Verify engineered features
# --------------------------------------------------

print("\n========== FEATURE VERIFICATION ==========")

new_features = [
    "average_time_per_event_hours",
    "time_since_previous_activity_hours",
    "average_time_between_events_hours",
    "activity_frequency",
    "unique_activity_ratio"
]

for column in new_features:
    print(
        f"{column}:",
        "Included" if column in df.columns else "Missing"
    )

# --------------------------------------------------
# 12. Save final modeling dataset
# --------------------------------------------------

df.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\n========== DATASET SAVED ==========")

print("Final shape:", df.shape)
print("Location:", OUTPUT_PATH)

print("\nFinal modeling dataset generation completed!")

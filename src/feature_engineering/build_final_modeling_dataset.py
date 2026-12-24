
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURE_PATH = (
    PROJECT_ROOT / "data" / "processed" / "process_features.csv"
)

TARGET_PATH = (
    PROJECT_ROOT / "data" / "processed" / "remaining_time_dataset.csv"
)

CASE_PATH = (
    PROJECT_ROOT / "data" / "processed" / "case_level_dataset.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "data" / "processed" / "final_modeling_dataset.csv"
)

print("Loading enhanced features and target datasets...")

features = pd.read_csv(FEATURE_PATH)

targets = pd.read_csv(TARGET_PATH)

cases = pd.read_csv(
    CASE_PATH,
    usecols=["case:concept:name", "total_events"]
)

# --------------------------------------------------
# 1. Prepare target dataset
# --------------------------------------------------

targets = targets[
    [
        "case_id",
        "prefix_length",
        "observed_remaining_time_hours"
    ]
]

# --------------------------------------------------
# 2. Merge enhanced features with target
# --------------------------------------------------

df = features.merge(
    targets,
    on=["case_id", "prefix_length"],
    how="inner",
    validate="one_to_one"
)

# --------------------------------------------------
# 3. Identify cases with future events
# --------------------------------------------------

cases = cases.rename(
    columns={"case:concept:name": "case_id"}
)

df = df.merge(
    cases,
    on="case_id",
    how="left",
    validate="many_to_one"
)

df["remaining_events"] = (
    df["total_events"] - df["prefix_length"]
)

# Exclude prefixes with no future events
df = df[df["remaining_events"] > 0].copy()

# --------------------------------------------------
# 4. Remove unnecessary columns
# --------------------------------------------------

excluded_columns = [
    "case_id",
    "current_activity",
    "total_events",
    "remaining_events",
    "activity_transitions"
]

# Remove outcome-related current activity indicators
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
# 5. Validate dataset
# --------------------------------------------------

print("\n========== ENHANCED MODELING DATASET ==========")

print("\nDataset shape:")
print(df.shape)

print("\nMissing values:")
print(df.isnull().sum().sum())

print("\nDuplicate records:")
print(df.duplicated().sum())

print("\nTarget statistics:")
print(df["observed_remaining_time_hours"].describe())

print("\nNew engineered features:")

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
# 6. Save dataset
# --------------------------------------------------

df.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\nFinal modeling dataset saved:")
print(OUTPUT_PATH)

print("\nEnhanced dataset preparation completed!")

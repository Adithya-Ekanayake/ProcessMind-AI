
from pathlib import Path

import pandas as pd

# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

EVENT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "event_log_clean.csv"
)

PREFIX_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "prefix_dataset.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "process_features.csv"
)

print("=" * 65)
print("BUILDING PROCESS FEATURES")
print("=" * 65)

# --------------------------------------------------
# 2. Load datasets
# --------------------------------------------------

print("\nLoading event log and prefix dataset...")

events = pd.read_csv(
    EVENT_PATH,
    usecols=[
        "case:concept:name",
        "concept:name",
        "time:timestamp",
    ],
)

prefixes = pd.read_csv(PREFIX_PATH)

events["time:timestamp"] = pd.to_datetime(
    events["time:timestamp"],
    utc=True,
)

prefixes["prefix_start_time"] = pd.to_datetime(
    prefixes["prefix_start_time"],
    utc=True,
)

prefixes["prefix_end_time"] = pd.to_datetime(
    prefixes["prefix_end_time"],
    utc=True,
)

events = events.sort_values(
    ["case:concept:name", "time:timestamp"]
).reset_index(drop=True)

print("Total events:", len(events))
print("Total cases:", events["case:concept:name"].nunique())
print("Total prefixes:", len(prefixes))

# --------------------------------------------------
# 3. Validate prefix dataset
# --------------------------------------------------

print("\nValidating prefix dataset...")

if prefixes.duplicated(
    subset=["case_id", "prefix_length"]
).any():
    raise ValueError("Duplicate case-prefix records found!")

if prefixes.isnull().any().any():
    raise ValueError("Missing values found in prefix dataset!")

event_cases = set(events["case:concept:name"].unique())
prefix_cases = set(prefixes["case_id"].unique())

if not prefix_cases.issubset(event_cases):
    raise ValueError("Some prefix cases do not exist in event log!")

# Group prefixes once for efficient lookup
prefix_groups = {
    case_id: group.sort_values("prefix_length")
    for case_id, group in prefixes.groupby("case_id", sort=False)
}

# --------------------------------------------------
# 4. Calculate features for each prefix
# --------------------------------------------------

print("\nCalculating prefix features...")

feature_records = []

for case_id, group in events.groupby(
    "case:concept:name",
    sort=False,
):

    if case_id not in prefix_groups:
        continue

    group = group.reset_index(drop=True)

    activity_list = group["concept:name"].tolist()
    timestamps = group["time:timestamp"].tolist()

    case_prefixes = prefix_groups[case_id]

    for row in case_prefixes.itertuples(index=False):

        prefix_length = int(row.prefix_length)

        # Use only events observed in this prefix
        activities = activity_list[:prefix_length]
        prefix_times = timestamps[:prefix_length]

        if len(activities) != prefix_length:
            raise ValueError(
                f"Insufficient events for case {case_id}, "
                f"prefix {prefix_length}"
            )

        # Activity features
        unique_count = len(set(activities))

        current_activity = activities[-1]

        activity_frequency = activities.count(
            current_activity
        )

        # Total elapsed time within the prefix
        elapsed_time_hours = (
            prefix_times[-1] - prefix_times[0]
        ).total_seconds() / 3600

        # Time between the last two observed events
        time_since_previous_activity_hours = (
            prefix_times[-1] - prefix_times[-2]
        ).total_seconds() / 3600

        # Average time between consecutive events
        average_time_between_events_hours = (
            elapsed_time_hours / (prefix_length - 1)
        )

        # Average elapsed time per observed event
        average_time_per_event_hours = (
            elapsed_time_hours / prefix_length
        )

        feature_records.append({
            "case_id": case_id,
            "prefix_length": prefix_length,
            "elapsed_time_hours": elapsed_time_hours,
            "unique_activities": unique_count,
            "activity_repetitions": prefix_length - unique_count,
            "average_time_per_event_hours": average_time_per_event_hours,
            "time_since_previous_activity_hours": time_since_previous_activity_hours,
            "average_time_between_events_hours": average_time_between_events_hours,
            "activity_frequency": activity_frequency,
            "unique_activity_ratio": unique_count / prefix_length,
            "activity_transitions": prefix_length - 1,
            "current_activity": current_activity,
        })

# --------------------------------------------------
# 5. Create feature dataset
# --------------------------------------------------

feature_df = pd.DataFrame(feature_records)

# --------------------------------------------------
# 6. One-hot encode current activity
# --------------------------------------------------

activity_encoded = pd.get_dummies(
    feature_df["current_activity"],
    prefix="activity",
    dtype=int,
)

feature_df = pd.concat(
    [feature_df, activity_encoded],
    axis=1,
)

# --------------------------------------------------
# 7. Validate features
# --------------------------------------------------

print("\n========== FEATURE VALIDATION ==========")

print("Dataset shape:", feature_df.shape)

print(
    "Total unique cases:",
    feature_df["case_id"].nunique(),
)

print(
    "Total prefix records:",
    len(feature_df),
)

print("\nPrefix distribution:")

print(
    feature_df["prefix_length"]
    .value_counts()
    .sort_index()
)

print("\nMissing values:", feature_df.isnull().sum().sum())

print(
    "Duplicate case-prefix records:",
    feature_df.duplicated(
        subset=["case_id", "prefix_length"]
    ).sum(),
)

print("\nFeature statistics:")

print(
    feature_df[
        [
            "elapsed_time_hours",
            "unique_activities",
            "activity_repetitions",
            "average_time_per_event_hours",
            "time_since_previous_activity_hours",
            "average_time_between_events_hours",
            "activity_frequency",
            "unique_activity_ratio",
            "activity_transitions",
        ]
    ].describe().round(4)
)

# --------------------------------------------------
# 8. Verify prefix lengths
# --------------------------------------------------

expected_prefix_lengths = {3, 5, 10, 15, 20, 25, 30, 35, 40}

actual_prefix_lengths = set(
    feature_df["prefix_length"].unique()
)

if actual_prefix_lengths != expected_prefix_lengths:
    raise ValueError(
        "Prefix length mismatch! "
        f"Expected {expected_prefix_lengths}, "
        f"got {actual_prefix_lengths}"
    )

if len(feature_df) != len(prefixes):
    raise ValueError(
        "Feature record count does not match prefix dataset!"
    )

# --------------------------------------------------
# 9. Save dataset
# --------------------------------------------------

feature_df.to_csv(
    OUTPUT_PATH,
    index=False,
)

print("\n========== FEATURE DATASET SAVED ==========")

print("Saved to:", OUTPUT_PATH)
print("Final shape:", feature_df.shape)

print("\nProcess feature generation completed!")

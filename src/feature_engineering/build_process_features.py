
from pathlib import Path
import pandas as pd

# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

EVENT_PATH = PROJECT_ROOT / "data" / "processed" / "event_log_clean.csv"
PREFIX_PATH = PROJECT_ROOT / "data" / "processed" / "prefix_dataset.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "process_features.csv"

print("Loading event log and prefix dataset...")

events = pd.read_csv(
    EVENT_PATH,
    usecols=[
        "case:concept:name",
        "concept:name",
        "time:timestamp"
    ]
)

prefixes = pd.read_csv(PREFIX_PATH)

events["time:timestamp"] = pd.to_datetime(
    events["time:timestamp"],
    utc=True
)

events = events.sort_values(
    ["case:concept:name", "time:timestamp"]
).reset_index(drop=True)

# --------------------------------------------------
# 2. Prepare event-level time information
# --------------------------------------------------

events["time_since_previous_event_hours"] = (
    events.groupby("case:concept:name")["time:timestamp"]
    .diff()
    .dt.total_seconds() / 3600
)

print("Event timestamps prepared.")

# --------------------------------------------------
# 3. Calculate features for each prefix
# --------------------------------------------------

feature_records = []

print("Calculating prefix features...")

for case_id, group in events.groupby("case:concept:name", sort=False):

    group = group.reset_index(drop=True)

    activity_list = group["concept:name"].tolist()
    timestamps = group["time:timestamp"].tolist()

    case_prefixes = prefixes[
        prefixes["case_id"] == case_id
    ]

    for row in case_prefixes.itertuples(index=False):

        prefix_length = int(row.prefix_length)

        # Use only events observed in this prefix
        activities = activity_list[:prefix_length]
        prefix_times = timestamps[:prefix_length]

        if len(activities) != prefix_length:
            raise ValueError(
                f"Insufficient events for case {case_id}"
            )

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
        if len(prefix_times) >= 2:
            time_since_previous_activity_hours = (
                prefix_times[-1] - prefix_times[-2]
            ).total_seconds() / 3600
        else:
            time_since_previous_activity_hours = 0

        # Average time between consecutive events
        average_time_between_events_hours = (
            elapsed_time_hours / (prefix_length - 1)
            if prefix_length > 1 else 0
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
            "current_activity": current_activity
        })

# --------------------------------------------------
# 4. Create feature dataset
# --------------------------------------------------

feature_df = pd.DataFrame(feature_records)

# --------------------------------------------------
# 5. One-hot encode current activity
# --------------------------------------------------

activity_encoded = pd.get_dummies(
    feature_df["current_activity"],
    prefix="activity",
    dtype=int
)

feature_df = pd.concat(
    [feature_df, activity_encoded],
    axis=1
)

# --------------------------------------------------
# 6. Validate features
# --------------------------------------------------

print("\n========== FEATURE VALIDATION ==========")

print("Dataset shape:", feature_df.shape)
print("Total cases:", feature_df["case_id"].nunique())

print("\nMissing values:")
print(feature_df.isnull().sum().sum())

print("\nDuplicate records:")
print(feature_df.duplicated(
    subset=["case_id", "prefix_length"]
).sum())

print("\nNew feature statistics:")
print(
    feature_df[
        [
            "average_time_per_event_hours",
            "time_since_previous_activity_hours",
            "average_time_between_events_hours",
            "activity_frequency",
            "unique_activity_ratio",
            "activity_transitions"
        ]
    ].describe()
)

# --------------------------------------------------
# 7. Save dataset
# --------------------------------------------------

feature_df.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\n========== FEATURE DATASET SAVED ==========")
print("Saved to:", OUTPUT_PATH)
print("Final shape:", feature_df.shape)


from pathlib import Path

import pandas as pd

# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

EVENT_LOG_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "event_log_clean.csv"
)

PROCESS_FEATURES_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "process_features.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "waiting_time_features.csv"
)

PREFIX_LENGTHS = [3, 5, 10, 15, 20, 25, 30, 35, 40]

print("=" * 65)
print("WAITING TIME FEATURE ENGINEERING")
print("=" * 65)

# --------------------------------------------------
# 2. Load datasets
# --------------------------------------------------

print("\nLoading datasets...")

events = pd.read_csv(
    EVENT_LOG_PATH,
    usecols=[
        "case:concept:name",
        "concept:name",
        "time:timestamp",
    ],
)

prefixes = pd.read_csv(
    PROCESS_FEATURES_PATH,
    usecols=[
        "case_id",
        "prefix_length",
    ],
)

events["time:timestamp"] = pd.to_datetime(
    events["time:timestamp"],
    utc=True,
)

print("Total events:", len(events))
print("Total prefix records:", len(prefixes))

# --------------------------------------------------
# 3. Validate prefix information
# --------------------------------------------------

if prefixes.duplicated(
    subset=["case_id", "prefix_length"]
).any():
    raise ValueError("Duplicate prefix keys found!")

actual_lengths = set(prefixes["prefix_length"].unique())

if actual_lengths != set(PREFIX_LENGTHS):
    raise ValueError(
        f"Unexpected prefix lengths: {actual_lengths}"
    )

# Group prefixes once for efficient lookup
prefix_groups = {
    case_id: set(group["prefix_length"].astype(int))
    for case_id, group in prefixes.groupby("case_id", sort=False)
}

# --------------------------------------------------
# 4. Sort events chronologically
# --------------------------------------------------

events = events.sort_values(
    ["case:concept:name", "time:timestamp"]
).reset_index(drop=True)

# --------------------------------------------------
# 5. Calculate waiting gaps
# --------------------------------------------------

print("\nCalculating event waiting times...")

events["previous_timestamp"] = (
    events.groupby("case:concept:name")["time:timestamp"]
    .shift(1)
)

events["previous_activity"] = (
    events.groupby("case:concept:name")["concept:name"]
    .shift(1)
)

events["waiting_hours"] = (
    events["time:timestamp"] - events["previous_timestamp"]
).dt.total_seconds() / 3600

# First event in each case has no previous event.
events["waiting_hours"] = events["waiting_hours"].fillna(0)

events["waiting_days"] = events["waiting_hours"] / 24

# --------------------------------------------------
# 6. Identify waiting-time categories
# --------------------------------------------------

events["wait_over_7_days"] = (
    events["waiting_days"] > 7
).astype(int)

events["wait_over_14_days"] = (
    events["waiting_days"] > 14
).astype(int)

# Attribute the gap to the previous activity.
events["incomplete_files_wait"] = (
    events["previous_activity"]
    == "W_Call incomplete files"
).astype(int)

events["after_offers_wait"] = (
    events["previous_activity"]
    == "W_Call after offers"
).astype(int)

# --------------------------------------------------
# 7. Generate prefix-level waiting features
# --------------------------------------------------

print("\nBuilding prefix-level waiting features...")

feature_rows = []

for case_id, case_events in events.groupby(
    "case:concept:name",
    sort=False,
):

    available_prefixes = prefix_groups.get(case_id)

    if not available_prefixes:
        continue

    case_events = case_events.reset_index(drop=True)

    # Convert columns to arrays for faster prefix slicing.
    waits = case_events["waiting_hours"].to_numpy()

    wait_over_7 = case_events["wait_over_7_days"].to_numpy()

    wait_over_14 = case_events["wait_over_14_days"].to_numpy()

    incomplete_mask = (
        case_events["incomplete_files_wait"].to_numpy()
    )

    offers_mask = (
        case_events["after_offers_wait"].to_numpy()
    )

    for prefix_length in PREFIX_LENGTHS:

        if prefix_length not in available_prefixes:
            continue

        if len(case_events) < prefix_length:
            raise ValueError(
                f"Insufficient events for case {case_id}, "
                f"prefix {prefix_length}"
            )

        # Only information available within this prefix.
        observed_waits = waits[:prefix_length]

        observed_incomplete_mask = incomplete_mask[:prefix_length]

        observed_offers_mask = offers_mask[:prefix_length]

        row = {
            "case_id": case_id,
            "prefix_length": prefix_length,

            "maximum_waiting_hours": (
                observed_waits.max()
            ),

            "average_waiting_hours": (
                observed_waits.mean()
            ),

            "waiting_periods_over_7_days": (
                wait_over_7[:prefix_length].sum()
            ),

            "waiting_periods_over_14_days": (
                wait_over_14[:prefix_length].sum()
            ),

            "waiting_after_incomplete_files_hours": (
                observed_waits[
                    observed_incomplete_mask == 1
                ].sum()
            ),

            "waiting_after_offers_hours": (
                observed_waits[
                    observed_offers_mask == 1
                ].sum()
            ),
        }

        feature_rows.append(row)

waiting_features = pd.DataFrame(feature_rows)

# --------------------------------------------------
# 8. Validate generated features
# --------------------------------------------------

print("\n========== FEATURE VALIDATION ==========")

expected_keys = (
    prefixes[["case_id", "prefix_length"]]
    .sort_values(["case_id", "prefix_length"])
    .reset_index(drop=True)
)

actual_keys = (
    waiting_features[["case_id", "prefix_length"]]
    .sort_values(["case_id", "prefix_length"])
    .reset_index(drop=True)
)

if not expected_keys.equals(actual_keys):
    raise ValueError(
        "Generated prefix records do not match process features!"
    )

if waiting_features.duplicated(
    subset=["case_id", "prefix_length"]
).any():
    raise ValueError("Duplicate prefix records found!")

if waiting_features.isnull().sum().sum() > 0:
    raise ValueError("Missing values found!")

if (waiting_features.select_dtypes(include="number") < 0).any().any():
    raise ValueError("Negative waiting-time values found!")

print("Rows:", len(waiting_features))
print("Columns:", len(waiting_features.columns))
print("Unique cases:", waiting_features["case_id"].nunique())
print(
    "Duplicate records:",
    waiting_features.duplicated(
        subset=["case_id", "prefix_length"]
    ).sum(),
)
print("Missing values:", waiting_features.isnull().sum().sum())

# --------------------------------------------------
# 9. Prefix distribution
# --------------------------------------------------

print("\nPrefix distribution:")

print(
    waiting_features["prefix_length"]
    .value_counts()
    .sort_index()
)

# --------------------------------------------------
# 10. Waiting-time feature statistics
# --------------------------------------------------

print("\nWaiting-time feature statistics:")

feature_columns = [
    "maximum_waiting_hours",
    "average_waiting_hours",
    "waiting_periods_over_7_days",
    "waiting_periods_over_14_days",
    "waiting_after_incomplete_files_hours",
    "waiting_after_offers_hours",
]

print(
    waiting_features[feature_columns]
    .describe()
    .round(4)
)

# --------------------------------------------------
# 11. Activity-specific waiting coverage
# --------------------------------------------------

print("\n========== ACTIVITY-SPECIFIC WAITING COVERAGE ==========")

for prefix_length in PREFIX_LENGTHS:

    subset = waiting_features[
        waiting_features["prefix_length"] == prefix_length
    ]

    incomplete_nonzero = (
        subset["waiting_after_incomplete_files_hours"] > 0
    ).sum()

    offers_nonzero = (
        subset["waiting_after_offers_hours"] > 0
    ).sum()

    print(
        f"Prefix {prefix_length:>2}: "
        f"Incomplete-files waiting: {incomplete_nonzero:>6} | "
        f"Offers waiting: {offers_nonzero:>6}"
    )

# --------------------------------------------------
# 12. Save dataset
# --------------------------------------------------

waiting_features.to_csv(
    OUTPUT_PATH,
    index=False,
)

print("\n========== DATASET SAVED ==========")

print("Saved to:", OUTPUT_PATH)
print("Final shape:", waiting_features.shape)

print("\nWaiting-time feature engineering completed!")

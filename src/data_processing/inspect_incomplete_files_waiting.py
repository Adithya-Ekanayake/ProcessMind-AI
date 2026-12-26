
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

EVENT_LOG_PATH = (
    PROJECT_ROOT / "data" / "processed" / "event_log_clean.csv"
)

print("=" * 65)
print("INCOMPLETE FILES EVENT SEQUENCE INVESTIGATION")
print("=" * 65)

# Load event information
events = pd.read_csv(
    EVENT_LOG_PATH,
    usecols=[
        "case:concept:name",
        "concept:name",
        "time:timestamp",
        "lifecycle:transition",
    ]
)

events["time:timestamp"] = pd.to_datetime(
    events["time:timestamp"],
    utc=True
)

events = events.sort_values(
    ["case:concept:name", "time:timestamp"]
).reset_index(drop=True)

# Identify incomplete-files events
mask = events["concept:name"] == "W_Call incomplete files"

incomplete_events = events[mask].copy()

print("\nTotal incomplete-files event records:",
      len(incomplete_events))

print(
    "Unique cases:",
    incomplete_events["case:concept:name"].nunique()
)

print("\nLifecycle transitions:")
print(
    incomplete_events["lifecycle:transition"]
    .value_counts(dropna=False)
)

# Select cases containing incomplete-files activity
case_ids = (
    incomplete_events["case:concept:name"]
    .drop_duplicates()
    .head(10)
)

print("\n========== EVENT SEQUENCES ==========")

for case_id in case_ids:

    case_events = events[
        events["case:concept:name"] == case_id
    ].copy()

    case_events["previous_activity"] = (
        case_events["concept:name"].shift(1)
    )

    case_events["previous_timestamp"] = (
        case_events["time:timestamp"].shift(1)
    )

    case_events["gap_hours"] = (
        case_events["time:timestamp"]
        - case_events["previous_timestamp"]
    ).dt.total_seconds() / 3600

    print("\nCase:", case_id)

    print(
        case_events[
            [
                "concept:name",
                "lifecycle:transition",
                "time:timestamp",
                "previous_activity",
                "gap_hours",
            ]
        ].to_string(index=False)
    )

print("\nInvestigation completed!")

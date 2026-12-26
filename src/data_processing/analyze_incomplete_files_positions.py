
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

EVENT_LOG_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "event_log_clean.csv"
)

print("=" * 60)
print("INCOMPLETE FILES ACTIVITY POSITION ANALYSIS")
print("=" * 60)

# 1. Load event log
print("\nLoading event log...")

events = pd.read_csv(
    EVENT_LOG_PATH,
    usecols=[
        "case:concept:name",
        "concept:name",
        "time:timestamp",
        "lifecycle:transition",
    ]
)

# 2. Convert timestamps before performing time calculations
events["time:timestamp"] = pd.to_datetime(
    events["time:timestamp"],
    utc=True,
    errors="coerce",
)

if events["time:timestamp"].isna().any():
    raise ValueError("Invalid or missing timestamps found!")

# 3. Sort events chronologically within each case
events = events.sort_values(
    ["case:concept:name", "time:timestamp"]
).reset_index(drop=True)

print("Total events:", len(events))
print("Total cases:", events["case:concept:name"].nunique())

# 4. Calculate event positions within cases
events["event_position"] = (
    events.groupby("case:concept:name").cumcount() + 1
)

# 5. Identify incomplete-files activity
incomplete = events[
    events["concept:name"] == "W_Call incomplete files"
].copy()

print("\n========== ACTIVITY OCCURRENCE ==========")

print("Total incomplete-files records:", len(incomplete))

print(
    "Cases containing incomplete-files activity:",
    incomplete["case:concept:name"].nunique()
)

# 6. Find the first occurrence position per case
first_positions = (
    incomplete.groupby("case:concept:name")["event_position"]
    .min()
)

print("\nFirst occurrence position statistics:")
print(first_positions.describe().round(2))

# 7. Check prefix coverage
print("\n========== PREFIX COVERAGE ==========")

for prefix_length in [3, 5, 10, 15, 20]:

    covered = (first_positions <= prefix_length).sum()

    percentage = (
        covered / len(first_positions) * 100
        if len(first_positions) > 0
        else 0
    )

    print(
        f"Prefix {prefix_length}: "
        f"{covered} cases ({percentage:.2f}%)"
    )

# 8. Calculate gaps between consecutive events
events["previous_activity"] = (
    events.groupby("case:concept:name")["concept:name"]
    .shift(1)
)

events["previous_timestamp"] = (
    events.groupby("case:concept:name")["time:timestamp"]
    .shift(1)
)

events["gap_hours"] = (
    events["time:timestamp"] - events["previous_timestamp"]
).dt.total_seconds() / 3600

# 9. Select gaps attributed to incomplete-files activity
incomplete_gaps = events[
    (
        events["previous_activity"]
        == "W_Call incomplete files"
    )
    & events["gap_hours"].notna()
    & (events["gap_hours"] > 0)
].copy()

print("\n========== GAPS AFTER INCOMPLETE-FILES EVENTS ==========")

print("Total positive gaps:", len(incomplete_gaps))

print(
    "Gaps of at least 1 hour:",
    (incomplete_gaps["gap_hours"] >= 1).sum()
)

print(
    "Gaps of at least 24 hours:",
    (incomplete_gaps["gap_hours"] >= 24).sum()
)

print(
    "Gaps of at least 7 days:",
    (incomplete_gaps["gap_hours"] >= 168).sum()
)

if not incomplete_gaps.empty:

    print("\nGap statistics in hours:")

    print(
        incomplete_gaps["gap_hours"]
        .describe()
        .round(4)
    )

    print("\nGap statistics in days:")

    print(
        (incomplete_gaps["gap_hours"] / 24)
        .describe()
        .round(4)
    )

# 10. Inspect lifecycle transitions
print("\n========== LIFECYCLE TRANSITIONS ==========")

print(
    incomplete["lifecycle:transition"]
    .value_counts(dropna=False)
)

# 11. Inspect largest waiting gaps
print("\n========== 10 LARGEST WAITING GAPS ==========")

if not incomplete_gaps.empty:

    largest_gaps = incomplete_gaps.nlargest(
        10,
        "gap_hours"
    )

    print(
        largest_gaps[
            [
                "case:concept:name",
                "previous_activity",
                "concept:name",
                "lifecycle:transition",
                "time:timestamp",
                "gap_hours",
            ]
        ].to_string(index=False)
    )

print("\nAnalysis completed!")

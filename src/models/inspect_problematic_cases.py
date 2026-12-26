
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed"
EVALUATION_DIR = PROJECT_ROOT / "reports" / "evaluation"

EVENT_LOG_PATH = DATA_DIR / "event_log_clean.csv"
WORST_CASES_PATH = EVALUATION_DIR / "worst_case_summary.csv"

OUTPUT_PATH = (
    EVALUATION_DIR / "problematic_case_event_histories.csv"
)

print("=" * 60)
print("PROBLEMATIC CASE EVENT HISTORY ANALYSIS")
print("=" * 60)

# 1. Load problematic case IDs
print("\nLoading problematic cases...")

worst_cases = pd.read_csv(WORST_CASES_PATH)

problematic_case_ids = worst_cases["case_id"].tolist()

print("Number of problematic cases:", len(problematic_case_ids))

# 2. Load event log
print("\nLoading cleaned event log...")

event_log = pd.read_csv(
    EVENT_LOG_PATH,
    usecols=[
        "case:concept:name",
        "concept:name",
        "time:timestamp",
    ]
)

event_log["time:timestamp"] = pd.to_datetime(
    event_log["time:timestamp"],
    utc=True
)

# 3. Filter the four problematic cases
print("\nExtracting event histories...")

problematic_events = event_log[
    event_log["case:concept:name"].isin(problematic_case_ids)
].copy()

problematic_events = problematic_events.sort_values(
    ["case:concept:name", "time:timestamp"]
)

# 4. Calculate time gaps between consecutive events
problematic_events["previous_event_time"] = (
    problematic_events.groupby("case:concept:name")[
        "time:timestamp"
    ].shift(1)
)

problematic_events["time_gap_hours"] = (
    problematic_events["time:timestamp"]
    - problematic_events["previous_event_time"]
).dt.total_seconds() / 3600

problematic_events["time_gap_days"] = (
    problematic_events["time_gap_hours"] / 24
)

# 5. Display individual case histories
print("\n1. CASE EVENT HISTORIES")
print("-" * 60)

for case_id in problematic_case_ids:

    case_events = problematic_events[
        problematic_events["case:concept:name"] == case_id
    ].copy()

    print(f"\nCASE: {case_id}")
    print("Total events:", len(case_events))

    print(
        case_events[
            [
                "time:timestamp",
                "concept:name",
                "time_gap_days",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.2f}"
        )
    )

# 6. Summarize time gaps
print("\n2. TIME GAP ANALYSIS")
print("-" * 60)

gap_summary = (
    problematic_events.groupby("case:concept:name")
    .agg(
        total_events=("concept:name", "count"),
        average_gap_hours=("time_gap_hours", "mean"),
        median_gap_hours=("time_gap_hours", "median"),
        maximum_gap_hours=("time_gap_hours", "max"),
        gaps_over_7_days=("time_gap_days", lambda x: (x > 7).sum()),
        gaps_over_30_days=("time_gap_days", lambda x: (x > 30).sum()),
    )
    .reset_index()
)

gap_summary["average_gap_days"] = (
    gap_summary["average_gap_hours"] / 24
)

gap_summary["maximum_gap_days"] = (
    gap_summary["maximum_gap_hours"] / 24
)

print(
    gap_summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.2f}"
    )
)

# 7. Save complete event histories
problematic_events.to_csv(
    OUTPUT_PATH,
    index=False
)

gap_summary.to_csv(
    EVALUATION_DIR / "problematic_case_gap_summary.csv",
    index=False
)

print("\n3. GENERATED FILES")
print("-" * 60)

print("problematic_case_event_histories.csv")
print("problematic_case_gap_summary.csv")

print("\nEvent history investigation completed!")

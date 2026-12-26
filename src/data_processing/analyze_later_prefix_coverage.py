
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

EVENT_LOG_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "event_log_clean.csv"
)

events = pd.read_csv(
    EVENT_LOG_PATH,
    usecols=[
        "case:concept:name",
        "concept:name",
        "time:timestamp",
    ],
)

events["time:timestamp"] = pd.to_datetime(
    events["time:timestamp"],
    utc=True,
)

events = events.sort_values(
    ["case:concept:name", "time:timestamp"]
).reset_index(drop=True)

events["event_position"] = (
    events.groupby("case:concept:name").cumcount() + 1
)

incomplete = events[
    events["concept:name"] == "W_Call incomplete files"
]

first_positions = (
    incomplete.groupby("case:concept:name")["event_position"]
    .min()
)

total_cases = events["case:concept:name"].nunique()
cases_with_activity = len(first_positions)

print("=" * 65)
print("LATER PREFIX COVERAGE ANALYSIS")
print("=" * 65)

print("Total cases:", total_cases)
print("Cases containing incomplete-files activity:", cases_with_activity)

print("\n========== PREFIX COVERAGE ==========")

prefix_lengths = [20, 25, 30, 35, 40, 45, 50, 60]

for prefix_length in prefix_lengths:

    covered = (first_positions <= prefix_length).sum()

    percentage_all = covered / total_cases * 100

    percentage_activity = (
        covered / cases_with_activity * 100
    )

    print(
        f"Prefix {prefix_length:>2}: "
        f"{covered:>5} cases | "
        f"{percentage_all:>5.2f}% of all cases | "
        f"{percentage_activity:>5.2f}% of cases with activity"
    )

print("\n========== EVENT POSITION DISTRIBUTION ==========")

print(
    first_positions.describe(
        percentiles=[0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
    ).round(2)
)

print("\nAnalysis completed!")

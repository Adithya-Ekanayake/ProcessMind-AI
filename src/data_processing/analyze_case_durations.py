
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "event_log_clean.csv"

OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "case_durations.csv"

print("Loading cleaned dataset...")

df = pd.read_csv(INPUT_PATH, parse_dates=["time:timestamp"])

# Calculate statistics for each case
case_stats = df.groupby("case:concept:name").agg(
    start_time=("time:timestamp", "min"),
    end_time=("time:timestamp", "max"),
    total_events=("concept:name", "count")
).reset_index()

# Calculate processing duration
case_stats["duration_hours"] = (
    case_stats["end_time"] - case_stats["start_time"]
).dt.total_seconds() / 3600

case_stats["duration_days"] = case_stats["duration_hours"] / 24

# Display statistics
print("\n========== CASE DURATION STATISTICS ==========")

print(case_stats["duration_days"].describe())

print("\n========== DURATION IN HOURS ==========")
print(case_stats["duration_hours"].describe())

print("\n========== LONGEST 10 CASES ==========")
print(
    case_stats.nlargest(10, "duration_days")[
        ["case:concept:name", "duration_days", "total_events"]
    ]
)

print("\n========== SHORTEST 10 CASES ==========")
print(
    case_stats.nsmallest(10, "duration_days")[
        ["case:concept:name", "duration_days", "total_events"]
    ]
)

# Save case-level dataset
case_stats.to_csv(OUTPUT_PATH, index=False)

print("\nCase duration analysis completed!")
print("Saved to:", OUTPUT_PATH)

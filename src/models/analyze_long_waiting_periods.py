
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed"
EVALUATION_DIR = PROJECT_ROOT / "reports" / "evaluation"

EVENT_LOG_PATH = DATA_DIR / "event_log_clean.csv"
WORST_CASES_PATH = EVALUATION_DIR / "worst_case_summary.csv"

OUTPUT_PATH = (
    EVALUATION_DIR / "long_waiting_period_analysis.csv"
)

print("=" * 60)
print("LONG WAITING PERIOD ANALYSIS")
print("=" * 60)

# 1. Load problematic case IDs
worst_cases = pd.read_csv(WORST_CASES_PATH)

problematic_case_ids = worst_cases["case_id"].tolist()

# 2. Load event data
print("\nLoading event log...")

df = pd.read_csv(
    EVENT_LOG_PATH,
    usecols=[
        "case:concept:name",
        "concept:name",
        "time:timestamp",
    ]
)

df["time:timestamp"] = pd.to_datetime(
    df["time:timestamp"],
    utc=True
)

# 3. Filter problematic applications
df = df[
    df["case:concept:name"].isin(problematic_case_ids)
].copy()

df = df.sort_values(
    ["case:concept:name", "time:timestamp"]
)

# 4. Identify the previous and next events
df["next_activity"] = (
    df.groupby("case:concept:name")["concept:name"]
    .shift(-1)
)

df["next_timestamp"] = (
    df.groupby("case:concept:name")["time:timestamp"]
    .shift(-1)
)

# 5. Calculate waiting time
df["waiting_hours"] = (
    df["next_timestamp"] - df["time:timestamp"]
).dt.total_seconds() / 3600

df["waiting_days"] = df["waiting_hours"] / 24

# Remove rows without a next event
df = df.dropna(subset=["waiting_days"])

# 6. Identify waiting periods exceeding 7 days
long_waits = df[
    df["waiting_days"] > 7
].copy()

print("\n1. LONG WAITING PERIODS")
print("-" * 60)

print("Total waiting periods over 7 days:", len(long_waits))

if len(long_waits) > 0:
    print(
        long_waits[
            [
                "case:concept:name",
                "concept:name",
                "next_activity",
                "waiting_days",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.2f}"
        )
    )

# 7. Identify activities most frequently followed by long waits
print("\n2. ACTIVITIES BEFORE LONG WAITING PERIODS")
print("-" * 60)

activity_analysis = (
    long_waits.groupby("concept:name")
    .agg(
        long_wait_count=("waiting_days", "count"),
        average_wait_days=("waiting_days", "mean"),
        maximum_wait_days=("waiting_days", "max"),
    )
    .reset_index()
    .sort_values(
        "long_wait_count",
        ascending=False
    )
)

print(activity_analysis.to_string(
    index=False,
    float_format=lambda x: f"{x:.2f}"
))

# 8. Compare all waiting periods by preceding activity
print("\n3. ACTIVITY WAITING-TIME SUMMARY")
print("-" * 60)

all_wait_summary = (
    df.groupby("concept:name")
    .agg(
        total_transitions=("waiting_days", "count"),
        average_wait_days=("waiting_days", "mean"),
        median_wait_days=("waiting_days", "median"),
        maximum_wait_days=("waiting_days", "max"),
        waits_over_7_days=("waiting_days", lambda x: (x > 7).sum()),
    )
    .reset_index()
    .sort_values(
        "average_wait_days",
        ascending=False
    )
)

print(all_wait_summary.head(15).to_string(
    index=False,
    float_format=lambda x: f"{x:.2f}"
))

# 9. Save analysis
long_waits.to_csv(
    OUTPUT_PATH,
    index=False
)

activity_analysis.to_csv(
    EVALUATION_DIR / "activities_before_long_waits.csv",
    index=False
)

all_wait_summary.to_csv(
    EVALUATION_DIR / "activity_waiting_time_summary.csv",
    index=False
)

print("\n4. GENERATED FILES")
print("-" * 60)
print("long_waiting_period_analysis.csv")
print("activities_before_long_waits.csv")
print("activity_waiting_time_summary.csv")

print("\nLong waiting period analysis completed!")

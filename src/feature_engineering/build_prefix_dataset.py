
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

EVENT_LOG_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "event_log_clean.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "prefix_dataset.csv"
)

PREFIX_LENGTHS = [3, 5, 10, 15, 20, 25, 30, 35, 40]

print("=" * 65)
print("BUILDING PREFIX DATASET")
print("=" * 65)

# 1. Load cleaned event log
print("\nLoading cleaned event log...")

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

print("Total events:", len(events))
print("Total cases:", events["case:concept:name"].nunique())

# 2. Generate prefixes
print("\nGenerating prefixes...")

prefix_records = []

for case_id, group in events.groupby(
    "case:concept:name",
    sort=False,
):

    group = group.reset_index(drop=True)

    for prefix_length in PREFIX_LENGTHS:

        if len(group) < prefix_length:
            continue

        prefix = group.iloc[:prefix_length]

        prefix_records.append(
            {
                "case_id": case_id,
                "prefix_length": prefix_length,
                "observed_events": " -> ".join(
                    prefix["concept:name"].astype(str)
                ),
                "prefix_start_time": prefix[
                    "time:timestamp"
                ].iloc[0],
                "prefix_end_time": prefix[
                    "time:timestamp"
                ].iloc[-1],
            }
        )

# 3. Create DataFrame
prefix_dataset = pd.DataFrame(prefix_records)

# 4. Validate dataset
print("\n========== VALIDATION ==========")

print("Total prefix records:", len(prefix_dataset))
print("Unique cases:", prefix_dataset["case_id"].nunique())

print("\nPrefix distribution:")

print(
    prefix_dataset["prefix_length"]
    .value_counts()
    .sort_index()
)

print("\nDuplicate case-prefix records:")

print(
    prefix_dataset.duplicated(
        subset=["case_id", "prefix_length"]
    ).sum()
)

print("\nMissing values:", prefix_dataset.isna().sum().sum())

# 5. Save dataset
prefix_dataset.to_csv(
    OUTPUT_PATH,
    index=False,
)

print("\nSaved:", OUTPUT_PATH)
print("Final shape:", prefix_dataset.shape)

print("\nPrefix dataset generation completed!")

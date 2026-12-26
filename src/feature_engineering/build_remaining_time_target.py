
from pathlib import Path

import pandas as pd

# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CASE_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "case_level_dataset.csv"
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
    / "remaining_time_dataset.csv"
)

print("=" * 65)
print("REMAINING TIME TARGET GENERATION")
print("=" * 65)

# --------------------------------------------------
# 2. Load datasets
# --------------------------------------------------

print("\nLoading datasets...")

cases = pd.read_csv(CASE_PATH)

prefixes = pd.read_csv(PREFIX_PATH)

cases["end_time"] = pd.to_datetime(
    cases["end_time"],
    utc=True,
)

prefixes["prefix_end_time"] = pd.to_datetime(
    prefixes["prefix_end_time"],
    utc=True,
)

print("Total cases:", len(cases))
print("Total prefixes:", len(prefixes))

# --------------------------------------------------
# 3. Validate source datasets
# --------------------------------------------------

print("\nValidating source datasets...")

if cases["case:concept:name"].duplicated().any():
    raise ValueError("Duplicate case IDs in case dataset!")

if prefixes.duplicated(
    subset=["case_id", "prefix_length"]
).any():
    raise ValueError("Duplicate case-prefix records!")

if cases["end_time"].isna().any():
    raise ValueError("Missing case end times found!")

if prefixes["prefix_end_time"].isna().any():
    raise ValueError("Missing prefix end times found!")

# --------------------------------------------------
# 4. Prepare case end times
# --------------------------------------------------

case_end_times = cases[
    ["case:concept:name", "end_time"]
].copy()

case_end_times = case_end_times.rename(
    columns={
        "case:concept:name": "case_id"
    }
)

# --------------------------------------------------
# 5. Merge prefixes with case end times
# --------------------------------------------------

print("\nMatching prefixes with case end times...")

df = prefixes.merge(
    case_end_times,
    on="case_id",
    how="left",
    validate="many_to_one",
)

# --------------------------------------------------
# 6. Calculate remaining-time target
# --------------------------------------------------

print("\nCalculating observed remaining time...")

df["observed_remaining_time_hours"] = (
    df["end_time"] - df["prefix_end_time"]
).dt.total_seconds() / 3600

# --------------------------------------------------
# 7. Validate target values
# --------------------------------------------------

print("\n========== TARGET VALIDATION ==========")

print("Total records:", len(df))

print(
    "Missing end times:",
    df["end_time"].isna().sum(),
)

print(
    "Missing target values:",
    df["observed_remaining_time_hours"].isna().sum(),
)

negative_count = (
    df["observed_remaining_time_hours"] < 0
).sum()

zero_count = (
    df["observed_remaining_time_hours"] == 0
).sum()

print("Negative targets:", negative_count)
print("Zero targets:", zero_count)

if negative_count > 0:
    raise ValueError("Negative remaining-time targets found!")

if df["observed_remaining_time_hours"].isna().any():
    raise ValueError("Missing remaining-time targets found!")

# --------------------------------------------------
# 8. Overall target statistics
# --------------------------------------------------

print("\n========== REMAINING TIME STATISTICS ==========")

print(
    df["observed_remaining_time_hours"]
    .describe()
    .round(4)
)

print("\nRemaining time in days:")

print(
    (df["observed_remaining_time_hours"] / 24)
    .describe()
    .round(4)
)

# --------------------------------------------------
# 9. Statistics by prefix length
# --------------------------------------------------

print("\n========== REMAINING TIME BY PREFIX ==========")

prefix_statistics = (
    df.groupby("prefix_length")[
        "observed_remaining_time_hours"
    ]
    .agg(
        [
            "count",
            "mean",
            "median",
            "min",
            "max",
        ]
    )
    .round(4)
)

print(prefix_statistics)

# --------------------------------------------------
# 10. Validate prefix coverage
# --------------------------------------------------

print("\n========== PREFIX DISTRIBUTION ==========")

print(
    df["prefix_length"]
    .value_counts()
    .sort_index()
)

expected_prefix_lengths = {
    3, 5, 10, 15, 20, 25, 30, 35, 40
}

actual_prefix_lengths = set(
    df["prefix_length"].unique()
)

if actual_prefix_lengths != expected_prefix_lengths:
    raise ValueError(
        f"Unexpected prefix lengths: {actual_prefix_lengths}"
    )

# --------------------------------------------------
# 11. Save remaining-time dataset
# --------------------------------------------------

df.to_csv(
    OUTPUT_PATH,
    index=False,
)

print("\n========== DATASET SAVED ==========")

print("Final shape:", df.shape)
print("Saved to:", OUTPUT_PATH)

print("\nRemaining-time target generation completed!")

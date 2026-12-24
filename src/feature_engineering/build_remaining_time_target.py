from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CASE_PATH = PROJECT_ROOT / "data" / "processed" / "case_level_dataset.csv"
PREFIX_PATH = PROJECT_ROOT / "data" / "processed" / "prefix_dataset.csv"

print("Loading datasets...")

cases = pd.read_csv(
    CASE_PATH,
    parse_dates=["end_time"]
)

prefixes = pd.read_csv(
    PREFIX_PATH,
    parse_dates=["prefix_end_time"]
)

print("\n========== REMAINING TIME TARGET ANALYSIS ==========")

# Keep only the case ID and its last recorded event time
case_end_times = cases[
    ["case:concept:name", "end_time"]
].copy()

case_end_times = case_end_times.rename(
    columns={"case:concept:name": "case_id"}
)

# Connect each prefix to its case's last recorded event
df = prefixes.merge(
    case_end_times,
    on="case_id",
    how="left",
    validate="many_to_one"
)

# Calculate observed remaining time in hours
df["observed_remaining_time_hours"] = (
    df["end_time"] - df["prefix_end_time"]
).dt.total_seconds() / 3600

print("\n1. Dataset information")
print("Total prefix records:", len(df))
print("Missing end times:", df["end_time"].isna().sum())

print("\n2. Remaining time statistics")
print(df["observed_remaining_time_hours"].describe())

print("\n3. Target validation")
print(
    "Negative values:",
    (df["observed_remaining_time_hours"] < 0).sum()
)

print(
    "Zero values:",
    (df["observed_remaining_time_hours"] == 0).sum()
)

print(
    "Missing target values:",
    df["observed_remaining_time_hours"].isna().sum()
)

print("\n4. Average remaining time by prefix length")
print(
    df.groupby("prefix_length")["observed_remaining_time_hours"]
    .mean()
)


# Save the dataset with the remaining-time target
OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "remaining_time_dataset.csv"
)

df.to_csv(OUTPUT_PATH, index=False)

print("\n5. Dataset saved")
print("Shape:", df.shape)
print("Location:", OUTPUT_PATH)


print("\nAnalysis completed!")
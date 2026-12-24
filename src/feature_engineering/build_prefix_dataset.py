from pathlib import Path
import pandas as pd

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "event_log_clean.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "prefix_dataset.csv"

print("Loading cleaned event log...")

events = pd.read_csv(INPUT_PATH)

# Convert timestamp column to datetime
events["time:timestamp"] = pd.to_datetime(
    events["time:timestamp"],
    utc=True
)

# Sort events by case and timestamp
events = events.sort_values(
    by=["case:concept:name", "time:timestamp"]
).reset_index(drop=True)

print("\nEvent log loaded successfully!")
print("Total events:", len(events))
print("Total cases:", events["case:concept:name"].nunique())
print("Total columns:", len(events.columns))




print("\nGenerating event prefixes...")

# Prefix lengths to generate
PREFIX_LENGTHS = [3, 5, 10, 15, 20]

prefix_records = []

# Process each case separately
for case_id, case_events in events.groupby("case:concept:name", sort=False):

    case_events = case_events.reset_index(drop=True)

    for prefix_length in PREFIX_LENGTHS:

        # Skip if the case has fewer events than required
        if len(case_events) < prefix_length:
            continue

        # Get events observed up to this point
        prefix = case_events.iloc[:prefix_length]

        prefix_records.append({
            "case_id": case_id,
            "prefix_length": prefix_length,
            "observed_events": " -> ".join(
                prefix["concept:name"].astype(str)
            ),
            "prefix_start_time": prefix["time:timestamp"].iloc[0],
            "prefix_end_time": prefix["time:timestamp"].iloc[-1]
        })

print("Prefix generation completed!")
print("Total prefixes generated:", len(prefix_records))




# Convert prefix records into a DataFrame
prefix_df = pd.DataFrame(prefix_records)

# Create output directory if it doesn't exist
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# Save prefix dataset
prefix_df.to_csv(OUTPUT_PATH, index=False)

print("\nPrefix dataset saved successfully!")
print("Dataset shape:", prefix_df.shape)
print("Saved location:", OUTPUT_PATH)

print("\nPrefix length distribution:")
print(prefix_df["prefix_length"].value_counts().sort_index())



print("\n========== PREFIX DATASET INSPECTION ==========")

print("\nFirst 5 records:")
print(prefix_df.head().to_string(index=False))

print("\nColumn names:")
print(prefix_df.columns.tolist())

print("\nMissing values:")
print(prefix_df.isnull().sum())

print("\nData types:")
print(prefix_df.dtypes)
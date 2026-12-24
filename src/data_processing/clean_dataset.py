
from pathlib import Path
import pandas as pd
import pm4py

# Project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = PROJECT_ROOT / "data" / "raw" / "BPI Challenge 2017.xes"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "event_log_clean.csv"

print("Loading original event log...")

df = pm4py.convert_to_dataframe(pm4py.read_xes(str(INPUT_PATH)))

print("Original events:", len(df))

# Remove exact duplicate rows
df = df.drop_duplicates()

# Convert timestamps to datetime
df["time:timestamp"] = pd.to_datetime(
    df["time:timestamp"], utc=True
)

# Sort events by case and timestamp
df = df.sort_values(
    by=["case:concept:name", "time:timestamp"]
).reset_index(drop=True)

# Check essential fields
df = df.dropna(
    subset=["case:concept:name", "concept:name", "time:timestamp"]
)

# Save processed dataset
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT_PATH, index=False)

print("\nCleaning completed!")
print("Remaining events:", len(df))
print("Total cases:", df["case:concept:name"].nunique())
print("Saved to:", OUTPUT_PATH)

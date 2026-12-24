
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "event_log_clean.csv"

print("Loading cleaned event log...")

df = pd.read_csv(INPUT_PATH, parse_dates=["time:timestamp"])

# Sort events chronologically within each case
df = df.sort_values(
    ["case:concept:name", "time:timestamp"]
)

# Extract the actual last event of each case
last_events = df.groupby("case:concept:name").tail(1).copy()

print("\n========== FINAL EVENT ACTIVITY + TRANSITION ==========")

final_patterns = (
    last_events
    .groupby(["concept:name", "lifecycle:transition"])
    .size()
    .sort_values(ascending=False)
)

print(final_patterns.to_string())

print("\n========== FINAL EVENT TRANSITION FREQUENCY ==========")

print(last_events["lifecycle:transition"].value_counts())

print("\n========== FINAL EVENT ORIGIN ==========")

print(last_events["EventOrigin"].value_counts())

print("\n========== FINAL EVENT SUMMARY ==========")

print("Total cases:", last_events["case:concept:name"].nunique())
print("Total final events:", len(last_events))

print("\nFinal event pattern analysis completed!")

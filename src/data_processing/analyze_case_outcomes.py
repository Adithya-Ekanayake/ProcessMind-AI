
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "event_log_clean.csv"

print("Loading cleaned event log...")

df = pd.read_csv(INPUT_PATH, parse_dates=["time:timestamp"])

# Sort events chronologically
df = df.sort_values(
    ["case:concept:name", "time:timestamp"]
)

# Get the final event of each case
last_events = df.groupby("case:concept:name").tail(1)

print("\n========== FINAL ACTIVITY FREQUENCY ==========")

print(
    last_events["concept:name"]
    .value_counts()
)

print("\n========== FINAL APPLICATION STATES ==========")

application_states = last_events[
    last_events["concept:name"].str.startswith("A_", na=False)
]

print(application_states["concept:name"].value_counts())

print("\n========== FINAL OFFER STATES ==========")

offer_states = last_events[
    last_events["concept:name"].str.startswith("O_", na=False)
]

print(offer_states["concept:name"].value_counts())

print("\n========== LIFECYCLE TRANSITIONS ==========")

print(last_events["lifecycle:transition"].value_counts())

print("\nOutcome inspection completed!")

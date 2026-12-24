
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

EVENT_PATH = PROJECT_ROOT / "data" / "processed" / "event_log_clean.csv"

DURATION_PATH = PROJECT_ROOT / "data" / "processed" / "case_durations.csv"

OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "case_level_dataset.csv"

print("Loading datasets...")

events = pd.read_csv(EVENT_PATH, parse_dates=["time:timestamp"])
durations = pd.read_csv(DURATION_PATH)

# One row per case: first available case attributes
case_attributes = events.groupby("case:concept:name").first().reset_index()

case_attributes = case_attributes[
    [
        "case:concept:name",
        "case:LoanGoal",
        "case:ApplicationType",
        "case:RequestedAmount"
    ]
]

# Application outcome indicators
outcomes = ["A_Pending", "A_Denied", "A_Cancelled"]

outcome_data = (
    events[events["concept:name"].isin(outcomes)]
    .drop_duplicates(["case:concept:name", "concept:name"])
    .pivot_table(
        index="case:concept:name",
        columns="concept:name",
        aggfunc="size",
        fill_value=0
    )
    .reset_index()
)

# Merge all case-level information
case_dataset = durations.merge(
    case_attributes,
    on="case:concept:name",
    how="left"
)

case_dataset = case_dataset.merge(
    outcome_data,
    on="case:concept:name",
    how="left"
)

# Ensure all outcome indicator columns exist
for outcome in outcomes:
    if outcome not in case_dataset.columns:
        case_dataset[outcome] = 0

    case_dataset[outcome] = (
        case_dataset[outcome].fillna(0).astype(int)
    )

print("\n========== CASE DATASET SUMMARY ==========")
print("Total cases:", len(case_dataset))
print("Total columns:", len(case_dataset.columns))

print("\n========== COLUMN NAMES ==========")
print(case_dataset.columns.tolist())

print("\n========== MISSING VALUES ==========")
print(case_dataset.isnull().sum())

# Save dataset
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
case_dataset.to_csv(OUTPUT_PATH, index=False)

print("\nCase-level dataset created successfully!")
print("Saved to:", OUTPUT_PATH)

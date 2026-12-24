
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "event_log_clean.csv"

df = pd.read_csv(INPUT_PATH)

# Activities to investigate
candidate_activities = [
    "A_Accepted",
    "A_Denied",
    "A_Cancelled",
    "A_Complete",
    "O_Cancelled"
]

print("========== APPLICATION COMPLETION INDICATORS ==========")

for activity in candidate_activities:

    matching_cases = df.loc[
        df["concept:name"] == activity,
        "case:concept:name"
    ].nunique()

    print(f"{activity}: {matching_cases} cases")

# Check whether each case contains any candidate activity
case_activity = df.groupby("case:concept:name")["concept:name"].agg(set)

print("\n========== CASES WITH CANDIDATE ACTIVITIES ==========")

for activity in candidate_activities:
    count = case_activity.apply(lambda activities: activity in activities).sum()
    print(f"{activity}: {count} cases")

# Check event dates
print("\n========== DATA COLLECTION PERIOD ==========")
print("First timestamp:", df["time:timestamp"].min())
print("Last timestamp:", df["time:timestamp"].max())

print("\nInspection completed!")

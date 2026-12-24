
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "event_log_clean.csv"

df = pd.read_csv(INPUT_PATH)

# Official application endpoint activities
terminal_activities = [
    "A_Pending",
    "A_Denied",
    "A_Cancelled"
]

# Find the cases containing each endpoint
case_sets = {}

print("========== APPLICATION OUTCOMES ==========")

for activity in terminal_activities:

    cases = set(
        df.loc[
            df["concept:name"] == activity,
            "case:concept:name"
        ].unique()
    )

    case_sets[activity] = cases

    print(f"{activity}: {len(cases)} cases")

# Check overlap between endpoint categories
print("\n========== OUTCOME OVERLAP ==========")

for i, activity_a in enumerate(terminal_activities):
    for activity_b in terminal_activities[i + 1:]:

        overlap = case_sets[activity_a] & case_sets[activity_b]

        print(f"{activity_a} AND {activity_b}: {len(overlap)} cases")

# Count cases with one or more endpoint activities
all_terminal_cases = set.union(*case_sets.values())

total_cases = df["case:concept:name"].nunique()

print("\n========== FINAL SUMMARY ==========")
print("Total cases:", total_cases)
print("Cases with endpoint activity:", len(all_terminal_cases))
print("Cases without endpoint activity:", total_cases - len(all_terminal_cases))

print("\nInspection completed!")

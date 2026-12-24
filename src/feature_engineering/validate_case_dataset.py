
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "case_level_dataset.csv"

df = pd.read_csv(INPUT_PATH)

print("========== CASE DATASET VALIDATION ==========")

# 1. Unique case IDs
print("\n1. Unique case IDs")
print("Total rows:", len(df))
print("Unique cases:", df["case:concept:name"].nunique())
print("Duplicate IDs:", df["case:concept:name"].duplicated().sum())

# 2. Outcome exclusivity
outcome_columns = ["A_Pending", "A_Denied", "A_Cancelled"]

outcome_total = df[outcome_columns].sum(axis=1)

print("\n2. Outcome distribution")
print(df[outcome_columns].sum())

print("\nCases with multiple outcomes:", (outcome_total > 1).sum())
print("Cases without outcomes:", (outcome_total == 0).sum())

# 3. Duration validity
print("\n3. Duration validation")
print("Negative durations:", (df["duration_days"] < 0).sum())
print("Zero durations:", (df["duration_days"] == 0).sum())
print("Missing durations:", df["duration_days"].isna().sum())

# 4. Event counts
print("\n4. Event count validation")
print("Cases with zero events:", (df["total_events"] == 0).sum())

# 5. Final summary
print("\n5. Dataset shape")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

print("\nValidation completed!")

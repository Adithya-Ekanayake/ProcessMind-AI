from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "process_features.csv"

df = pd.read_csv(INPUT_PATH)

print("========== PROCESS FEATURE VALIDATION ==========")

print("\n1. Dataset information")
print("Rows:", len(df))
print("Columns:", len(df.columns))

print("\n2. Missing values")
print("Total missing:", df.isnull().sum().sum())

print("\n3. Duplicate records")
print("Duplicate rows:", df.duplicated().sum())

print("\n4. Prefix length distribution")
print(df["prefix_length"].value_counts().sort_index())

print("\n5. Feature validation")

feature_columns = [
    "elapsed_time_hours",
    "unique_activities",
    "activity_repetitions"
]

for column in feature_columns:
    print(f"\n{column}")
    print("Minimum:", df[column].min())
    print("Maximum:", df[column].max())

print("\n6. Encoded activity validation")

activity_columns = [
    column for column in df.columns
    if column.startswith("activity_")
    and column != "activity_repetitions"
]

print("Activity columns:", len(activity_columns))
print("Invalid values:", (~df[activity_columns].isin([0, 1])).sum().sum())

print("\nValidation completed!")
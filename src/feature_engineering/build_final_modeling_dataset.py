from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "data" / "processed" / "modeling_dataset.csv"
CASE_PATH = PROJECT_ROOT / "data" / "processed" / "case_level_dataset.csv"

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "final_modeling_dataset.csv"
)

print("Loading datasets...")

df = pd.read_csv(MODEL_PATH)
cases = pd.read_csv(CASE_PATH)

print("\n========== FINAL MODELING DATASET ==========")

# Identify cases with more events than the observed prefix
case_counts = cases[
    ["case:concept:name", "total_events"]
].rename(
    columns={"case:concept:name": "case_id"}
)

df = df.merge(
    case_counts,
    on="case_id",
    how="left",
    validate="many_to_one"
)

# Remove prefixes without future events
df["remaining_events"] = (
    df["total_events"] - df["prefix_length"]
)

df = df[df["remaining_events"] > 0].copy()

# Remove identifiers and non-feature columns
excluded_columns = [
    "case_id",
    "total_events",
    "remaining_events"
]

# Remove outcome-related current activity indicators
outcome_columns = [
    "activity_A_Accepted",
    "activity_A_Cancelled",
    "activity_A_Denied",
    "activity_A_Pending"
]

df = df.drop(
    columns=excluded_columns + outcome_columns,
    errors="ignore"
)

# Save
df.to_csv(OUTPUT_PATH, index=False)

print("\n1. Final dataset shape")
print(df.shape)

print("\n2. Missing values")
print(df.isnull().sum().sum())

print("\n3. Remaining-time target statistics")
print(
    df["observed_remaining_time_hours"].describe()
)

print("\n4. Remaining feature columns")
print(df.columns.tolist())

print("\n5. Dataset saved")
print(OUTPUT_PATH)

print("\nFinal dataset preparation completed!")
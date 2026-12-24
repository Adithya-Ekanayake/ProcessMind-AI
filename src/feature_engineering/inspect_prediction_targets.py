from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CASE_PATH = PROJECT_ROOT / "data" / "processed" / "case_level_dataset.csv"
PREFIX_PATH = PROJECT_ROOT / "data" / "processed" / "prefix_dataset.csv"

print("Loading datasets...")

cases = pd.read_csv(CASE_PATH, parse_dates=["start_time", "end_time"])
prefixes = pd.read_csv(
    PREFIX_PATH,
    parse_dates=["prefix_start_time", "prefix_end_time"]
)

print("\n========== PREDICTION TARGET INSPECTION ==========")

print("\n1. Case dataset")
print("Total cases:", len(cases))
print("Missing end times:", cases["end_time"].isna().sum())
print("Missing durations:", cases["duration_hours"].isna().sum())

print("\n2. Case activity indicators")
outcome_columns = ["A_Pending", "A_Denied", "A_Cancelled"]

for column in outcome_columns:
    print(f"{column}: {cases[column].sum()}")

print("\n3. Cases without activity indicators")
print(
    "Cases without indicators:",
    (cases[outcome_columns].sum(axis=1) == 0).sum()
)

print("\n4. Prefix dataset")
print("Total prefixes:", len(prefixes))
print("Unique cases:", prefixes["case_id"].nunique())

print("\n5. Prefixes per case")
print(prefixes.groupby("case_id").size().value_counts().sort_index())

print("\nInspection completed!")
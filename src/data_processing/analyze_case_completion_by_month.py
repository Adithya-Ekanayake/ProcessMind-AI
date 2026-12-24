
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "event_log_clean.csv"

df = pd.read_csv(INPUT_PATH, parse_dates=["time:timestamp"])

# Find the first and last event of each case
case_stats = df.groupby("case:concept:name").agg(
    start_time=("time:timestamp", "min"),
    end_time=("time:timestamp", "max")
).reset_index()

# Identify application outcome activities
outcomes = ["A_Pending", "A_Denied", "A_Cancelled"]

outcome_cases = (
    df[df["concept:name"].isin(outcomes)]
    .groupby("case:concept:name")["concept:name"]
    .agg(lambda x: ", ".join(sorted(set(x))))
    .reset_index(name="application_outcomes")
)

case_stats = case_stats.merge(
    outcome_cases,
    on="case:concept:name",
    how="left"
)

case_stats["has_application_outcome"] = (
    case_stats["application_outcomes"].notna()
)

# Group cases by the month they started
case_stats["start_month"] = (
    case_stats["start_time"].dt.to_period("M").astype(str)
)

monthly = case_stats.groupby("start_month").agg(
    total_cases=("case:concept:name", "count"),
    cases_with_outcome=("has_application_outcome", "sum")
)

monthly["cases_without_outcome"] = (
    monthly["total_cases"] - monthly["cases_with_outcome"]
)

monthly["outcome_percentage"] = (
    monthly["cases_with_outcome"] /
    monthly["total_cases"] * 100
).round(2)

print("\n========== CASE OUTCOMES BY START MONTH ==========")
print(monthly.to_string())

print("\n========== OVERALL SUMMARY ==========")
print("Total cases:", len(case_stats))
print("Cases with outcome:", case_stats["has_application_outcome"].sum())
print("Cases without outcome:", (~case_stats["has_application_outcome"]).sum())

print("\nAnalysis completed!")

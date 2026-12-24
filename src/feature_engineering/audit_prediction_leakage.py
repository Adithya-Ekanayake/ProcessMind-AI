from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PREFIX_PATH = PROJECT_ROOT / "data" / "processed" / "prefix_dataset.csv"
CASE_PATH = PROJECT_ROOT / "data" / "processed" / "case_level_dataset.csv"
MODEL_PATH = PROJECT_ROOT / "data" / "processed" / "modeling_dataset.csv"

prefixes = pd.read_csv(PREFIX_PATH)
cases = pd.read_csv(CASE_PATH)
model = pd.read_csv(MODEL_PATH)

print("========== PREDICTION LEAKAGE AUDIT ==========")

# Add total event count to each prefix
case_counts = cases[
    ["case:concept:name", "total_events"]
].rename(columns={"case:concept:name": "case_id"})

audit = prefixes.merge(
    case_counts,
    on="case_id",
    how="left",
    validate="many_to_one"
)

# Calculate events remaining after each observed prefix
audit["remaining_events"] = (
    audit["total_events"] - audit["prefix_length"]
)

print("\n1. Future event availability")
print("Prefixes with future events:",
      (audit["remaining_events"] > 0).sum())

print("Prefixes with no future events:",
      (audit["remaining_events"] == 0).sum())

print("Prefixes with negative remaining events:",
      (audit["remaining_events"] < 0).sum())

print("\n2. Zero-target records")
print(
    "Zero remaining-time targets:",
    (model["observed_remaining_time_hours"] == 0).sum()
)

print("\n3. Outcome-related activities visible as current activity")

outcome_activities = [
    "A_Accepted",
    "A_Cancelled",
    "A_Denied",
    "A_Pending"
]

for activity in outcome_activities:
    column = f"activity_{activity}"
    if column in model.columns:
        print(f"{activity}: {model[column].sum()}")

print("\n4. Target statistics for prefixes with future events")

valid_case_ids = audit.loc[
    audit["remaining_events"] > 0,
    ["case_id", "prefix_length", "prefix_end_time"]
]

valid_model = model.merge(
    valid_case_ids,
    on=["case_id", "prefix_length"],
    how="inner"
)

print(
    valid_model["observed_remaining_time_hours"].describe()
)

print("\nAudit completed!")
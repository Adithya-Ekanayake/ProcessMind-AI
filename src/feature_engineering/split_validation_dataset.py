
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "processed"

print("Loading datasets...")

modeling_df = pd.read_csv(
    DATA_DIR / "final_modeling_dataset.csv"
)

feature_keys = pd.read_csv(
    DATA_DIR / "process_features.csv",
    usecols=["case_id", "prefix_length"]
)

target_keys = pd.read_csv(
    DATA_DIR / "remaining_time_dataset.csv",
    usecols=["case_id", "prefix_length"]
)

case_df = pd.read_csv(
    DATA_DIR / "case_level_dataset.csv",
    usecols=[
        "case:concept:name",
        "start_time",
        "total_events"
    ]
).rename(
    columns={"case:concept:name": "case_id"}
)

# Reconstruct the exact row sequence used to build the
# final modeling dataset. Preserve the original feature order.
keys = feature_keys.merge(
    target_keys,
    on=["case_id", "prefix_length"],
    how="inner",
    validate="one_to_one",
    sort=False
)

keys = keys.merge(
    case_df[["case_id", "total_events"]],
    on="case_id",
    how="left",
    validate="many_to_one",
    sort=False
)

keys = keys[
    keys["total_events"] > keys["prefix_length"]
].copy()

# Check row alignment before attaching case IDs
if len(keys) != len(modeling_df):
    raise ValueError(
        "Reconstructed metadata row count does not match "
        "the final modeling dataset."
    )

if not keys["prefix_length"].reset_index(drop=True).equals(
    modeling_df["prefix_length"].reset_index(drop=True)
):
    raise ValueError(
        "Prefix ordering mismatch. Do not create the split."
    )

# Attach case IDs using the preserved original row order
df = modeling_df.copy()

df.insert(
    0,
    "case_id",
    keys["case_id"].to_numpy()
)

# Restore case start times
df = df.merge(
    case_df[["case_id", "start_time"]],
    on="case_id",
    how="left",
    validate="many_to_one",
    sort=False
)

df["start_time"] = pd.to_datetime(
    df["start_time"],
    utc=True
)

if df["start_time"].isna().any():
    raise ValueError("Missing case start times detected.")

# Chronological ordering of all unique cases
case_order = (
    df[["case_id", "start_time"]]
    .drop_duplicates()
    .sort_values(["start_time", "case_id"])
    .reset_index(drop=True)
)

# Reconstruct original 80% training period
original_split_index = int(len(case_order) * 0.80)

original_train_cases = set(
    case_order.iloc[:original_split_index]["case_id"]
)

original_test_cases = set(
    case_order.iloc[original_split_index:]["case_id"]
)

original_train_df = df[
    df["case_id"].isin(original_train_cases)
].copy()

# Split original training period chronologically:
# 80% new training, 20% validation
training_case_order = case_order[
    case_order["case_id"].isin(original_train_cases)
].reset_index(drop=True)

validation_split_index = int(
    len(training_case_order) * 0.80
)

new_train_cases = set(
    training_case_order.iloc[:validation_split_index]["case_id"]
)

validation_cases = set(
    training_case_order.iloc[validation_split_index:]["case_id"]
)

new_train_df = original_train_df[
    original_train_df["case_id"].isin(new_train_cases)
].copy()

validation_df = original_train_df[
    original_train_df["case_id"].isin(validation_cases)
].copy()

# Preserve test dataset
test_df = pd.read_csv(
    DATA_DIR / "test_dataset.csv"
)

# Remove metadata from model inputs
metadata_columns = ["case_id", "start_time"]

new_train_df = new_train_df.drop(
    columns=metadata_columns
)

validation_df = validation_df.drop(
    columns=metadata_columns
)

# --------------------------------------------------
# Validation checks
# --------------------------------------------------

assert new_train_cases.isdisjoint(validation_cases)
assert new_train_cases.isdisjoint(original_test_cases)
assert validation_cases.isdisjoint(original_test_cases)

assert len(new_train_df) + len(validation_df) == len(original_train_df)

assert list(new_train_df.columns) == list(validation_df.columns)
assert list(new_train_df.columns) == list(test_df.columns)

assert new_train_df.isnull().sum().sum() == 0
assert validation_df.isnull().sum().sum() == 0

# --------------------------------------------------
# Save datasets
# --------------------------------------------------

new_train_df.to_csv(
    DATA_DIR / "train_dataset.csv",
    index=False
)

validation_df.to_csv(
    DATA_DIR / "validation_dataset.csv",
    index=False
)

# --------------------------------------------------
# Summary
# --------------------------------------------------

print("\n========== VERIFIED TRAIN / VALIDATION SPLIT ==========")

print("Total cases:", len(case_order))
print("Original training cases:", len(original_train_cases))
print("Original testing cases:", len(original_test_cases))

print("\nNew training cases:", len(new_train_cases))
print("Validation cases:", len(validation_cases))

print("\nNew training rows:", len(new_train_df))
print("Validation rows:", len(validation_df))

print("\nTraining shape:", new_train_df.shape)
print("Validation shape:", validation_df.shape)
print("Test shape:", test_df.shape)

print("\nMissing values:")
print("Training:", new_train_df.isnull().sum().sum())
print("Validation:", validation_df.isnull().sum().sum())

print("\nCase overlap:", len(
    new_train_cases.intersection(validation_cases)
))

print("\nTraining date range:")
print(training_case_order.iloc[:validation_split_index]["start_time"].min())
print(training_case_order.iloc[:validation_split_index]["start_time"].max())

print("\nValidation date range:")
print(training_case_order.iloc[validation_split_index:]["start_time"].min())
print(training_case_order.iloc[validation_split_index:]["start_time"].max())

print("\nTest date range:")
print(case_order.iloc[original_split_index:]["start_time"].min())
print(case_order.iloc[original_split_index:]["start_time"].max())

print("\nExisting test dataset preserved.")

print("\nVerified validation split completed!")

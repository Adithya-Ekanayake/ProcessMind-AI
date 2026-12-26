
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "processed"

EXPERIMENTAL_PATH = DATA_DIR / "experimental_modeling_dataset.csv"
PROCESS_FEATURES_PATH = DATA_DIR / "process_features.csv"
REMAINING_TIME_PATH = DATA_DIR / "remaining_time_dataset.csv"
CASE_DATASET_PATH = DATA_DIR / "case_level_dataset.csv"

TRAIN_OUTPUT = DATA_DIR / "experimental_train_dataset.csv"
VALIDATION_OUTPUT = DATA_DIR / "experimental_validation_dataset.csv"
TEST_OUTPUT = DATA_DIR / "experimental_test_dataset.csv"

KEY_COLUMNS = ["case_id", "prefix_length"]
TARGET = "observed_remaining_time_hours"

print("=" * 60)
print("EXPERIMENTAL CHRONOLOGICAL DATASET SPLIT")
print("=" * 60)

# 1. Load experimental dataset
print("\n1. Loading experimental dataset...")

experimental_df = pd.read_csv(EXPERIMENTAL_PATH)

print("Experimental rows:", len(experimental_df))
print("Experimental columns:", len(experimental_df.columns))

if TARGET not in experimental_df.columns:
    raise ValueError(f"Missing target column: {TARGET}")

# 2. Reconstruct case and prefix identifiers
print("\n2. Reconstructing case and prefix identifiers...")

process_df = pd.read_csv(
    PROCESS_FEATURES_PATH,
    usecols=KEY_COLUMNS
)

remaining_df = pd.read_csv(
    REMAINING_TIME_PATH,
    usecols=KEY_COLUMNS + [TARGET]
)

metadata = process_df.merge(
    remaining_df,
    on=KEY_COLUMNS,
    how="inner",
    validate="one_to_one"
)

metadata = metadata[
    metadata[TARGET] > 0
].copy()

if len(metadata) != len(experimental_df):
    raise ValueError(
        f"Metadata row count ({len(metadata)}) does not match "
        f"experimental dataset ({len(experimental_df)})!"
    )

# Verify target values and row order
if not metadata[TARGET].reset_index(drop=True).equals(
    experimental_df[TARGET].reset_index(drop=True)
):
    raise ValueError(
        "Metadata and experimental dataset row order do not match!"
    )

print("Identifiers reconstructed successfully!")
print("Target values and row order verified!")

# 3. Attach identifiers
print("\n3. Attaching identifiers...")

experimental_df = experimental_df.copy()

experimental_df["case_id"] = metadata["case_id"].values
experimental_df["prefix_length"] = metadata["prefix_length"].values

# 4. Attach case start times
print("\n4. Attaching case start times...")

case_df = pd.read_csv(
    CASE_DATASET_PATH,
    usecols=["case:concept:name", "start_time"]
)

case_df = case_df.rename(
    columns={"case:concept:name": "case_id"}
)

case_df["start_time"] = pd.to_datetime(
    case_df["start_time"],
    utc=True
)

experimental_df = experimental_df.merge(
    case_df,
    on="case_id",
    how="left",
    validate="many_to_one"
)

if experimental_df["start_time"].isnull().any():
    raise ValueError("Missing case start times detected!")

# 5. Establish chronological case order
print("\n5. Establishing chronological case order...")

case_order = (
    experimental_df[["case_id", "start_time"]]
    .drop_duplicates()
    .sort_values("start_time")["case_id"]
    .tolist()
)

total_cases = len(case_order)

train_end = int(total_cases * 0.64)
validation_end = int(total_cases * 0.80)

train_cases = set(case_order[:train_end])

validation_cases = set(
    case_order[train_end:validation_end]
)

test_cases = set(case_order[validation_end:])

# 6. Split records by case
print("\n6. Splitting records by case...")

train_df = experimental_df[
    experimental_df["case_id"].isin(train_cases)
].copy()

validation_df = experimental_df[
    experimental_df["case_id"].isin(validation_cases)
].copy()

test_df = experimental_df[
    experimental_df["case_id"].isin(test_cases)
].copy()

# 7. Sort rows consistently
print("\n7. Sorting records...")

sort_columns = [
    "start_time",
    "case_id",
    "prefix_length"
]

train_df = train_df.sort_values(sort_columns)
validation_df = validation_df.sort_values(sort_columns)
test_df = test_df.sort_values(sort_columns)

# 8. Remove temporary metadata
metadata_columns = [
    "case_id",
    "prefix_length",
    "start_time"
]

train_df = train_df.drop(columns=metadata_columns)
validation_df = validation_df.drop(columns=metadata_columns)
test_df = test_df.drop(columns=metadata_columns)

# 9. Validate split
print("\n8. Validating split...")

if train_cases & validation_cases:
    raise ValueError("Training and validation cases overlap!")

if train_cases & test_cases:
    raise ValueError("Training and test cases overlap!")

if validation_cases & test_cases:
    raise ValueError("Validation and test cases overlap!")

if (
    len(train_df) + len(validation_df) + len(test_df)
    != len(experimental_df)
):
    raise ValueError("Split row counts do not match!")

for name, df in [
    ("Training", train_df),
    ("Validation", validation_df),
    ("Testing", test_df)
]:
    if df.isnull().sum().sum() > 0:
        raise ValueError(f"Missing values detected in {name} dataset!")

    if list(df.columns) != list(experimental_df.drop(
        columns=metadata_columns
    ).columns):
        raise ValueError(f"Column mismatch in {name} dataset!")

# 10. Save datasets
print("\n9. Saving datasets...")

train_df.to_csv(TRAIN_OUTPUT, index=False)
validation_df.to_csv(VALIDATION_OUTPUT, index=False)
test_df.to_csv(TEST_OUTPUT, index=False)

# 11. Display results
print("\n========== SPLIT RESULTS ==========")

print("\nTraining:")
print("Cases:", len(train_cases))
print("Rows:", len(train_df))

print("\nValidation:")
print("Cases:", len(validation_cases))
print("Rows:", len(validation_df))

print("\nTesting:")
print("Cases:", len(test_cases))
print("Rows:", len(test_df))

print("\nTotal cases:", total_cases)
print("Total rows:", len(train_df) + len(validation_df) + len(test_df))

print("\nPredictors:", len(train_df.columns) - 1)
print("Target:", TARGET)

print("\nCase overlap: 0")
print("Missing values: 0")

print("\nGenerated files:")
print(TRAIN_OUTPUT)
print(VALIDATION_OUTPUT)
print(TEST_OUTPUT)

print("\nExperimental chronological split completed!")

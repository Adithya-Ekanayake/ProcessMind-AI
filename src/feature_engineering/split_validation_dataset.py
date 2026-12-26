
import pandas as pd
from pathlib import Path

# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "processed"

FINAL_PATH = DATA_DIR / "final_modeling_dataset.csv"
FEATURE_PATH = DATA_DIR / "process_features.csv"
TARGET_PATH = DATA_DIR / "remaining_time_dataset.csv"
CASE_PATH = DATA_DIR / "case_level_dataset.csv"

TRAIN_PATH = DATA_DIR / "train_dataset.csv"
VALIDATION_PATH = DATA_DIR / "validation_dataset.csv"
TEST_PATH = DATA_DIR / "test_dataset.csv"

print("=" * 65)
print("CHRONOLOGICAL TRAIN / VALIDATION / TEST SPLIT")
print("=" * 65)

# --------------------------------------------------
# 2. Load datasets
# --------------------------------------------------

print("\nLoading datasets...")

modeling_df = pd.read_csv(FINAL_PATH)

feature_keys = pd.read_csv(
    FEATURE_PATH,
    usecols=["case_id", "prefix_length"]
)

targets = pd.read_csv(
    TARGET_PATH,
    usecols=[
        "case_id",
        "prefix_length",
        "observed_remaining_time_hours"
    ]
)

case_df = pd.read_csv(
    CASE_PATH,
    usecols=[
        "case:concept:name",
        "start_time",
        "total_events"
    ]
).rename(
    columns={
        "case:concept:name": "case_id"
    }
)

print("Modeling dataset:", modeling_df.shape)
print("Feature keys:", feature_keys.shape)
print("Target records:", targets.shape)
print("Case records:", case_df.shape)

# --------------------------------------------------
# 3. Reconstruct exact modeling dataset keys
# --------------------------------------------------

print("\nReconstructing modeling dataset keys...")

keys = feature_keys.merge(
    targets,
    on=["case_id", "prefix_length"],
    how="inner",
    validate="one_to_one",
    sort=False
)

if len(keys) != len(feature_keys):
    raise ValueError("Feature and target keys do not match!")

keys = keys.merge(
    case_df[["case_id", "total_events"]],
    on="case_id",
    how="left",
    validate="many_to_one",
    sort=False
)

if keys["total_events"].isna().any():
    raise ValueError("Missing case event counts!")

# Apply the exact same filters used in final modeling dataset
keys = keys[
    (keys["total_events"] > keys["prefix_length"])
    & (keys["observed_remaining_time_hours"] > 0)
].copy()

keys = keys.reset_index(drop=True)

# --------------------------------------------------
# 4. Verify row alignment
# --------------------------------------------------

print("\nVerifying row alignment...")

if len(keys) != len(modeling_df):
    raise ValueError(
        f"Row count mismatch: {len(keys)} vs {len(modeling_df)}"
    )

if not keys["prefix_length"].equals(
    modeling_df["prefix_length"].reset_index(drop=True)
):
    raise ValueError("Prefix ordering mismatch!")

print("Row alignment verified:", len(keys))

# --------------------------------------------------
# 5. Restore case IDs and start times
# --------------------------------------------------

df = modeling_df.copy()

df.insert(
    0,
    "case_id",
    keys["case_id"].to_numpy()
)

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
    raise ValueError("Missing case start times!")

# --------------------------------------------------
# 6. Chronological ordering of unique cases
# --------------------------------------------------

case_order = (
    df[["case_id", "start_time"]]
    .drop_duplicates()
    .sort_values(
        ["start_time", "case_id"]
    )
    .reset_index(drop=True)
)

if len(case_order) != 31509:
    raise ValueError(
        f"Unexpected unique case count: {len(case_order)}"
    )

# --------------------------------------------------
# 7. Reconstruct original 80/20 split
# --------------------------------------------------

original_split_index = int(
    len(case_order) * 0.80
)

original_train_cases = set(
    case_order.iloc[:original_split_index]["case_id"]
)

original_test_cases = set(
    case_order.iloc[original_split_index:]["case_id"]
)

original_train_df = df[
    df["case_id"].isin(original_train_cases)
].copy()

# --------------------------------------------------
# 8. Split training period into 80/20
# --------------------------------------------------

training_case_order = (
    case_order[
        case_order["case_id"].isin(original_train_cases)
    ]
    .reset_index(drop=True)
)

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

# --------------------------------------------------
# 9. Preserve and verify test dataset
# --------------------------------------------------

test_df = pd.read_csv(TEST_PATH)

expected_test_df = df[
    df["case_id"].isin(original_test_cases)
].copy()

expected_test_df = expected_test_df.drop(
    columns=["case_id", "start_time"]
).reset_index(drop=True)

if len(expected_test_df) != len(test_df):
    raise ValueError("Existing test row count does not match!")

if list(expected_test_df.columns) != list(test_df.columns):
    raise ValueError("Test feature columns do not match!")

if not expected_test_df.equals(test_df.reset_index(drop=True)):
    raise ValueError(
        "Existing test dataset differs from reconstructed test data!"
    )

print("Existing test dataset verified and preserved.")

# --------------------------------------------------
# 10. Remove metadata from training and validation
# --------------------------------------------------

metadata_columns = [
    "case_id",
    "start_time"
]

new_train_df = new_train_df.drop(
    columns=metadata_columns
).reset_index(drop=True)

validation_df = validation_df.drop(
    columns=metadata_columns
).reset_index(drop=True)

# --------------------------------------------------
# 11. Validate all three datasets
# --------------------------------------------------

print("\n========== VALIDATION CHECKS ==========")

if not new_train_cases.isdisjoint(validation_cases):
    raise ValueError("Training/validation case overlap!")

if not new_train_cases.isdisjoint(original_test_cases):
    raise ValueError("Training/test case overlap!")

if not validation_cases.isdisjoint(original_test_cases):
    raise ValueError("Validation/test case overlap!")

if (
    len(new_train_df) + len(validation_df)
    != len(original_train_df)
):
    raise ValueError("Training and validation row counts do not match!")

if list(new_train_df.columns) != list(validation_df.columns):
    raise ValueError("Training/validation columns differ!")

if list(new_train_df.columns) != list(test_df.columns):
    raise ValueError("Training/test columns differ!")

for name, dataset in [
    ("Training", new_train_df),
    ("Validation", validation_df),
    ("Testing", test_df)
]:
    if dataset.isna().any().any():
        raise ValueError(f"Missing values in {name} dataset!")

    if dataset.duplicated().any():
        raise ValueError(f"Duplicate rows in {name} dataset!")

# --------------------------------------------------
# 12. Save training and validation datasets
# --------------------------------------------------

new_train_df.to_csv(
    TRAIN_PATH,
    index=False
)

validation_df.to_csv(
    VALIDATION_PATH,
    index=False
)

# --------------------------------------------------
# 13. Summary
# --------------------------------------------------

print("\n========== FINAL DATASET SPLIT ==========")

print("Total cases:", len(case_order))
print("Original training cases:", len(original_train_cases))
print("Original testing cases:", len(original_test_cases))

print("\nNew training cases:", len(new_train_cases))
print("Validation cases:", len(validation_cases))

print("\nTraining rows:", len(new_train_df))
print("Validation rows:", len(validation_df))
print("Testing rows:", len(test_df))

print("\nTraining shape:", new_train_df.shape)
print("Validation shape:", validation_df.shape)
print("Testing shape:", test_df.shape)

print("\nPrefix distribution - Training:")
print(new_train_df["prefix_length"].value_counts().sort_index())

print("\nPrefix distribution - Validation:")
print(validation_df["prefix_length"].value_counts().sort_index())

print("\nPrefix distribution - Testing:")
print(test_df["prefix_length"].value_counts().sort_index())

print("\nMissing values:")
print("Training:", new_train_df.isna().sum().sum())
print("Validation:", validation_df.isna().sum().sum())
print("Testing:", test_df.isna().sum().sum())

print("\nCase overlap:")
print(
    len(new_train_cases.intersection(validation_cases))
    + len(new_train_cases.intersection(original_test_cases))
    + len(validation_cases.intersection(original_test_cases))
)

print("\nTraining date range:")
print(training_case_order.iloc[:validation_split_index]["start_time"].min())
print(training_case_order.iloc[:validation_split_index]["start_time"].max())

print("\nValidation date range:")
print(training_case_order.iloc[validation_split_index:]["start_time"].min())
print(training_case_order.iloc[validation_split_index:]["start_time"].max())

print("\nTesting date range:")
print(case_order.iloc[original_split_index:]["start_time"].min())
print(case_order.iloc[original_split_index:]["start_time"].max())

print("\nSaved:")
print(TRAIN_PATH)
print(VALIDATION_PATH)
print("\nExisting test dataset was not modified.")

print("\nChronological three-way split completed successfully!")

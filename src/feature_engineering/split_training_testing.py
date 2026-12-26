
import pandas as pd
from pathlib import Path

# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "processed"

FINAL_DATA_PATH = DATA_DIR / "final_modeling_dataset.csv"
FEATURE_PATH = DATA_DIR / "process_features.csv"
TARGET_PATH = DATA_DIR / "remaining_time_dataset.csv"
CASE_PATH = DATA_DIR / "case_level_dataset.csv"

TRAIN_PATH = DATA_DIR / "train_dataset.csv"
TEST_PATH = DATA_DIR / "test_dataset.csv"

print("=" * 65)
print("CHRONOLOGICAL TRAINING / TESTING SPLIT")
print("=" * 65)

# --------------------------------------------------
# 2. Load datasets
# --------------------------------------------------

print("\nLoading datasets...")

modeling_df = pd.read_csv(FINAL_DATA_PATH)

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
)

case_df = case_df.rename(
    columns={
        "case:concept:name": "case_id"
    }
)

print("Modeling dataset:", modeling_df.shape)
print("Feature keys:", feature_keys.shape)
print("Target records:", targets.shape)
print("Case records:", case_df.shape)

# --------------------------------------------------
# 3. Reconstruct modeling dataset keys
# --------------------------------------------------

print("\nReconstructing case IDs...")

keys = feature_keys.merge(
    targets,
    on=["case_id", "prefix_length"],
    how="inner",
    validate="one_to_one"
)

if len(keys) != len(feature_keys):
    raise ValueError(
        "Feature and target keys do not match!"
    )

# --------------------------------------------------
# 4. Apply the same filters as final dataset
# --------------------------------------------------

keys = keys.merge(
    case_df[["case_id", "total_events"]],
    on="case_id",
    how="left",
    validate="many_to_one"
)

if keys["total_events"].isna().any():
    raise ValueError("Missing case event counts!")

keys = keys[
    (keys["total_events"] > keys["prefix_length"])
    & (keys["observed_remaining_time_hours"] > 0)
].copy()

keys = keys[
    ["case_id", "prefix_length"]
].reset_index(drop=True)

# --------------------------------------------------
# 5. Verify alignment with final modeling dataset
# --------------------------------------------------

print("\nVerifying modeling dataset alignment...")

if len(keys) != len(modeling_df):
    raise ValueError(
        f"Row count mismatch! Keys: {len(keys)}, "
        f"Modeling dataset: {len(modeling_df)}"
    )

if "case_id" in modeling_df.columns:
    raise ValueError(
        "Unexpected case_id column in final modeling dataset."
    )

if "prefix_length" not in modeling_df.columns:
    raise ValueError(
        "prefix_length missing from final modeling dataset."
    )

if not (
    keys["prefix_length"].to_numpy()
    == modeling_df["prefix_length"].to_numpy()
).all():
    raise ValueError(
        "Prefix length ordering does not match modeling dataset!"
    )

print("Row alignment verified:", len(keys))

# Restore case IDs using the verified row order
df = modeling_df.copy()

df.insert(
    0,
    "case_id",
    keys["case_id"].to_numpy()
)

# --------------------------------------------------
# 6. Restore case start times
# --------------------------------------------------

df = df.merge(
    case_df[["case_id", "start_time"]],
    on="case_id",
    how="left",
    validate="many_to_one"
)

df["start_time"] = pd.to_datetime(
    df["start_time"],
    utc=True
)

if df["start_time"].isna().any():
    raise ValueError("Missing case start times detected!")

# --------------------------------------------------
# 7. Chronological split by unique cases
# --------------------------------------------------

print("\nCreating chronological case split...")

case_order = (
    df[["case_id", "start_time"]]
    .drop_duplicates()
    .sort_values(
        ["start_time", "case_id"]
    )
    .reset_index(drop=True)
)

split_index = int(len(case_order) * 0.80)

train_cases = set(
    case_order.iloc[:split_index]["case_id"]
)

test_cases = set(
    case_order.iloc[split_index:]["case_id"]
)

# --------------------------------------------------
# 8. Create training and testing datasets
# --------------------------------------------------

train_df = df[
    df["case_id"].isin(train_cases)
].copy()

test_df = df[
    df["case_id"].isin(test_cases)
].copy()

# Verify case separation
if not train_cases.isdisjoint(test_cases):
    raise ValueError("Case overlap detected!")

if set(train_df["case_id"]) != train_cases:
    raise ValueError("Training case assignment mismatch!")

if set(test_df["case_id"]) != test_cases:
    raise ValueError("Testing case assignment mismatch!")

# --------------------------------------------------
# 9. Remove metadata from model inputs
# --------------------------------------------------

metadata_columns = [
    "case_id",
    "start_time"
]

train_df = train_df.drop(
    columns=metadata_columns
)

test_df = test_df.drop(
    columns=metadata_columns
)

# --------------------------------------------------
# 10. Save datasets
# --------------------------------------------------

train_df.to_csv(
    TRAIN_PATH,
    index=False
)

test_df.to_csv(
    TEST_PATH,
    index=False
)

# --------------------------------------------------
# 11. Summary and validation
# --------------------------------------------------

print("\n========== CHRONOLOGICAL SPLIT RESULTS ==========")

print("Total filtered rows:", len(df))
print("Total unique cases:", len(case_order))

print("\nTraining cases:", len(train_cases))
print("Testing cases:", len(test_cases))

print("\nTraining rows:", len(train_df))
print("Testing rows:", len(test_df))

print("\nTraining shape:", train_df.shape)
print("Testing shape:", test_df.shape)

print("\nPrefix distribution - Training:")
print(
    train_df["prefix_length"]
    .value_counts()
    .sort_index()
)

print("\nPrefix distribution - Testing:")
print(
    test_df["prefix_length"]
    .value_counts()
    .sort_index()
)

print("\nMissing values:")
print("Training:", train_df.isna().sum().sum())
print("Testing:", test_df.isna().sum().sum())

print("\nDuplicate rows:")
print("Training:", train_df.duplicated().sum())
print("Testing:", test_df.duplicated().sum())

print(
    "\nCase overlap:",
    len(train_cases.intersection(test_cases))
)

print("\nTraining date range:")
print(
    case_order.iloc[:split_index]["start_time"].min()
)
print(
    case_order.iloc[:split_index]["start_time"].max()
)

print("\nTesting date range:")
print(
    case_order.iloc[split_index:]["start_time"].min()
)
print(
    case_order.iloc[split_index:]["start_time"].max()
)

print("\nSaved datasets:")
print(TRAIN_PATH)
print(TEST_PATH)

print("\nChronological split completed successfully!")

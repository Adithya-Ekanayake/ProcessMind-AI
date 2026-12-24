
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "processed"

FINAL_DATA_PATH = DATA_DIR / "final_modeling_dataset.csv"
CASE_PATH = DATA_DIR / "case_level_dataset.csv"

TRAIN_PATH = DATA_DIR / "train_dataset.csv"
TEST_PATH = DATA_DIR / "test_dataset.csv"

print("Loading enhanced modeling dataset...")

# Load enhanced features and target
modeling_df = pd.read_csv(FINAL_DATA_PATH)

# Load case metadata
case_df = pd.read_csv(
    CASE_PATH,
    usecols=[
        "case:concept:name",
        "start_time",
        "total_events"
    ]
)

case_df = case_df.rename(
    columns={"case:concept:name": "case_id"}
)

# Restore case metadata
df = modeling_df.merge(
    case_df[["case_id", "start_time"]],
    on="case_id",
    how="left",
    validate="many_to_one"
) if "case_id" in modeling_df.columns else None

# The final modeling dataset excludes case_id.
# Restore case_id using the matching feature/target keys.
if df is None:
    feature_df = pd.read_csv(
        DATA_DIR / "process_features.csv",
        usecols=["case_id", "prefix_length"]
    )

    target_keys = pd.read_csv(
        DATA_DIR / "remaining_time_dataset.csv",
        usecols=["case_id", "prefix_length"]
    )

    keys = feature_df.merge(
        target_keys,
        on=["case_id", "prefix_length"],
        how="inner",
        validate="one_to_one"
    )

    # Apply the same future-event filter used during final dataset creation.
    event_counts = case_df[["case_id", "total_events"]]

    keys = keys.merge(
        event_counts,
        on="case_id",
        how="left",
        validate="many_to_one"
    )

    keys = keys[
        keys["total_events"] > keys["prefix_length"]
    ].copy()

    if len(keys) != len(modeling_df):
        raise ValueError(
            "Metadata row count does not match final modeling dataset."
        )

    df = modeling_df.copy()

    df.insert(0, "case_id", keys["case_id"].to_numpy())

    df = df.merge(
        case_df[["case_id", "start_time"]],
        on="case_id",
        how="left",
        validate="many_to_one"
    )

# Parse case start times
df["start_time"] = pd.to_datetime(
    df["start_time"],
    utc=True
)

if df["start_time"].isna().any():
    raise ValueError("Missing case start times detected.")

# Chronological split by unique cases
case_order = (
    df[["case_id", "start_time"]]
    .drop_duplicates()
    .sort_values(["start_time", "case_id"])
)

split_index = int(len(case_order) * 0.80)

train_cases = set(
    case_order.iloc[:split_index]["case_id"]
)

test_cases = set(
    case_order.iloc[split_index:]["case_id"]
)

# Create training and testing datasets
train_df = df[df["case_id"].isin(train_cases)].copy()
test_df = df[df["case_id"].isin(test_cases)].copy()

# Verify no case overlap
assert train_cases.isdisjoint(test_cases)

# Remove metadata from model inputs
metadata_columns = ["case_id", "start_time"]

train_df = train_df.drop(columns=metadata_columns)
test_df = test_df.drop(columns=metadata_columns)

# Save datasets
train_df.to_csv(TRAIN_PATH, index=False)
test_df.to_csv(TEST_PATH, index=False)

# Summary
print("\n========== ENHANCED DATASET SPLIT ==========")

print("Total filtered rows:", len(df))
print("Total unique cases:", len(case_order))

print("\nTraining cases:", len(train_cases))
print("Testing cases:", len(test_cases))

print("Training rows:", len(train_df))
print("Testing rows:", len(test_df))

print("\nTraining shape:", train_df.shape)
print("Testing shape:", test_df.shape)

print("\nMissing values:")
print("Training:", train_df.isnull().sum().sum())
print("Testing:", test_df.isnull().sum().sum())

print("\nDuplicate rows:")
print("Training:", train_df.duplicated().sum())
print("Testing:", test_df.duplicated().sum())

print("\nCase overlap:", len(train_cases.intersection(test_cases)))

print("\nTraining date range:")
print(case_order.iloc[:split_index]["start_time"].min())
print(case_order.iloc[:split_index]["start_time"].max())

print("\nTesting date range:")
print(case_order.iloc[split_index:]["start_time"].min())
print(case_order.iloc[split_index:]["start_time"].max())

print("\nSaved:")
print(TRAIN_PATH)
print(TEST_PATH)

print("\nEnhanced chronological split completed successfully!")

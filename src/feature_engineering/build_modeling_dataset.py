from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURE_PATH = PROJECT_ROOT / "data" / "processed" / "process_features.csv"
TARGET_PATH = PROJECT_ROOT / "data" / "processed" / "remaining_time_dataset.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "modeling_dataset.csv"

print("Loading datasets...")

features = pd.read_csv(FEATURE_PATH)
targets = pd.read_csv(TARGET_PATH)

print("\n========== MODELING DATASET PREPARATION ==========")

# Select only prediction-time features
feature_columns = [
    "case_id",
    "prefix_length",
    "elapsed_time_hours",
    "unique_activities",
    "activity_repetitions",
]

# Add one-hot encoded activity columns
activity_columns = [
    column for column in features.columns
    if column.startswith("activity_")
    and column != "activity_repetitions"
]

feature_columns.extend(activity_columns)

X = features[feature_columns].copy()

# Select target and case identifier
y = targets[
    ["case_id", "observed_remaining_time_hours"]
].copy()

# Match each prefix with its exact target
merge_keys = [
    "case_id",
    "prefix_length",
    "prefix_end_time"
]

df = features.merge(
    targets[
        merge_keys + ["observed_remaining_time_hours"]
    ],
    on=merge_keys,
    how="inner",
    validate="one_to_one"
)

# Keep only the selected model features and target
df = df[
    feature_columns + ["observed_remaining_time_hours"]
]

print("\n1. Modeling dataset")
print("Rows:", len(df))
print("Columns:", len(df.columns))

print("\n2. Missing values")
print(df.isnull().sum().sum())

print("\n3. Duplicate records")
print(df.duplicated().sum())

print("\n4. Selected features")
print(feature_columns)

print("\n5. Target statistics")
print(df["observed_remaining_time_hours"].describe())

print("\n6. Dataset preview")
print(df.head())

df.to_csv(OUTPUT_PATH, index=False)

print("\nModeling dataset saved!")
print("Location:", OUTPUT_PATH)
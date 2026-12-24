from pathlib import Path
import pandas as pd

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "prefix_dataset.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "process_features.csv"

print("Loading prefix dataset...")

df = pd.read_csv(
    INPUT_PATH,
    parse_dates=["prefix_start_time", "prefix_end_time"]
)

print("\nPrefix dataset loaded successfully!")
print("Total prefix records:", len(df))
print("Total cases:", df["case_id"].nunique())
print("Columns:", df.columns.tolist())





# Calculate elapsed processing time in hours
df["elapsed_time_hours"] = (
    df["prefix_end_time"] - df["prefix_start_time"]
).dt.total_seconds() / 3600

print("\nElapsed processing time calculated!")

print("\nElapsed time statistics (hours):")
print(df["elapsed_time_hours"].describe())





# Calculate number of unique activities
df["unique_activities"] = df["observed_events"].apply(
    lambda x: len(set(x.split(" -> ")))
)

print("\nUnique activities calculated!")

print("\nUnique activity statistics:")
print(df["unique_activities"].describe())




# Calculate repeated activity occurrences
df["activity_repetitions"] = (
    df["prefix_length"] - df["unique_activities"]
)

print("\nActivity repetitions calculated!")

print("\nActivity repetition statistics:")
print(df["activity_repetitions"].describe())




# Extract the most recent activity
df["current_activity"] = df["observed_events"].apply(
    lambda x: x.split(" -> ")[-1]
)

print("\nCurrent activity extracted!")

print("\nMost frequent current activities:")
print(df["current_activity"].value_counts().head(10))





# One-hot encode current activity
activity_encoded = pd.get_dummies(
    df["current_activity"],
    prefix="activity",
    dtype=int
)

# Add encoded columns to the dataset
df = pd.concat([df, activity_encoded], axis=1)

print("\nCurrent activities encoded successfully!")
print("Number of activity categories:", activity_encoded.shape[1])

print("\nEncoded activity columns:")
print(activity_encoded.columns.tolist())

print("\nSample encoded records:")
print(activity_encoded.head())



# Save engineered process features
df.to_csv(OUTPUT_PATH, index=False)

print("\n========== FEATURE DATASET SAVED ==========")

print("Dataset shape:", df.shape)
print("Total features:", df.shape[1])

print("\nMissing values:")
print(df.isnull().sum().sum())

print("\nSaved location:")
print(OUTPUT_PATH)

from pathlib import Path
import pm4py

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Dataset location
DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "BPI Challenge 2017.xes"

print("Loading BPI Challenge 2017 event log...")
print("This may take a few minutes because the file is large.")

# Read the XES event log
event_log = pm4py.read_xes(str(DATASET_PATH))

print("\nDataset loaded successfully!")

# Convert event log into a DataFrame
df = pm4py.convert_to_dataframe(event_log)

# Basic information
print("\n--- DATASET OVERVIEW ---")
print("Number of events:", len(df))
print("Number of columns:", len(df.columns))

print("\n--- COLUMN NAMES ---")
print(df.columns.tolist())

print("\n--- FIRST 5 ROWS ---")
print(df.head())

print("\n--- DATA TYPES ---")
print(df.dtypes)

print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

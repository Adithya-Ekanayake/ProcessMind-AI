
from pathlib import Path
import pm4py

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "BPI Challenge 2017.xes"

print("Loading event log...")
event_log = pm4py.read_xes(str(DATASET_PATH))
df = pm4py.convert_to_dataframe(event_log)

# 1. Activity frequency
print("\n========== ACTIVITY FREQUENCY ==========")
print(
    df["concept:name"]
    .value_counts()
    .to_string()
)

# 2. Lifecycle transitions
print("\n========== LIFECYCLE TRANSITIONS ==========")
print(df["lifecycle:transition"].value_counts().to_string())

# 3. Case statistics
case_counts = df.groupby("case:concept:name").size()

print("\n========== CASE STATISTICS ==========")
print("Total cases:", df["case:concept:name"].nunique())
print("Average events per case:", round(case_counts.mean(), 2))
print("Minimum events per case:", case_counts.min())
print("Maximum events per case:", case_counts.max())

# 4. Timestamp range
print("\n========== TIMESTAMP RANGE ==========")
print("First event:", df["time:timestamp"].min())
print("Last event:", df["time:timestamp"].max())

# 5. Case attribute examples
print("\n========== CASE ATTRIBUTES ==========")
for column in [
    "case:LoanGoal",
    "case:ApplicationType",
    "case:RequestedAmount",
    "Accepted",
    "Selected"
]:
    print(f"\n{column}:")
    print(df[column].value_counts(dropna=False).head(10).to_string())

print("\nExploration completed!")


from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "event_log_clean.csv"

df = pd.read_csv(INPUT_PATH, parse_dates=["time:timestamp"])

endpoints = ["A_Pending", "A_Denied", "A_Cancelled"]

# Get the last recorded event for each case
last_events = (
    df.sort_values("time:timestamp")
    .groupby("case:concept:name")
    .tail(1)
    .set_index("case:concept:name")
)

print("========== ENDPOINT VERIFICATION ==========")

for activity in endpoints:

    endpoint_rows = df[df["concept:name"] == activity]

    endpoint_cases = endpoint_rows[
        ["case:concept:name", "time:timestamp"]
    ].drop_duplicates("case:concept:name")

    endpoint_cases = endpoint_cases.set_index("case:concept:name")

    # Compare endpoint timestamp with final case timestamp
    comparison = endpoint_cases.join(
        last_events[["time:timestamp"]],
        lsuffix="_endpoint",
        rsuffix="_last"
    )

    final_count = (
        comparison["time:timestamp_endpoint"]
        == comparison["time:timestamp_last"]
    ).sum()

    later_count = len(comparison) - final_count

    print(f"\n{activity}")
    print("Cases:", len(comparison))
    print("Endpoint is last event:", final_count)
    print("Events recorded after endpoint:", later_count)

print("\nVerification completed!")


from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "event_log_clean.csv"

df = pd.read_csv(INPUT_PATH, parse_dates=["time:timestamp"])

df = df.sort_values(
    ["case:concept:name", "time:timestamp"]
)

outcomes = ["A_Pending", "A_Denied", "A_Cancelled"]

for outcome in outcomes:

    print(f"\n========== AFTER {outcome} ==========")

    # Find cases containing this application outcome
    outcome_cases = df.loc[
        df["concept:name"] == outcome,
        "case:concept:name"
    ].unique()

    subset = df[df["case:concept:name"].isin(outcome_cases)]

    # Identify events occurring after the outcome
    outcome_times = (
        df[df["concept:name"] == outcome]
        .groupby("case:concept:name")["time:timestamp"]
        .min()
    )

    later_events = subset[
        subset.apply(
            lambda row: row["time:timestamp"] >
            outcome_times.get(row["case:concept:name"]),
            axis=1
        )
    ]

    print("Subsequent activity frequency:")
    print(later_events["concept:name"].value_counts().head(15))

print("\nPost-outcome analysis completed!")

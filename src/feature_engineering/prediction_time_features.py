from collections import Counter
import re

import numpy as np
import pandas as pd


OUTCOME_ACTIVITIES = {
    "A_Accepted",
    "A_Cancelled",
    "A_Denied",
    "A_Pending",
}


def build_prediction_time_features(
    events: pd.DataFrame,
    prefixes: pd.DataFrame,
) -> pd.DataFrame:
    required_event_columns = {"case_id", "activity", "timestamp"}
    required_prefix_columns = {
        "case_id",
        "prefix_length",
        "prefix_end_time",
    }

    missing_event_columns = required_event_columns - set(events.columns)
    missing_prefix_columns = required_prefix_columns - set(prefixes.columns)

    if missing_event_columns:
        raise ValueError(
            f"Events are missing columns: {sorted(missing_event_columns)}"
        )

    if missing_prefix_columns:
        raise ValueError(
            f"Prefixes are missing columns: {sorted(missing_prefix_columns)}"
        )

    events = events[
        ["case_id", "activity", "timestamp"]
    ].copy()
    prefixes = prefixes[
        ["case_id", "prefix_length", "prefix_end_time"]
    ].copy().reset_index(drop=True)

    if events.empty or prefixes.empty:
        raise ValueError("Events and prefixes must not be empty.")

    if events.isna().any().any():
        raise ValueError("Events contain missing values.")

    if prefixes.isna().any().any():
        raise ValueError("Prefixes contain missing values.")

    if prefixes.duplicated(
        subset=["case_id", "prefix_length"]
    ).any():
        raise ValueError("Duplicate case-prefix records found.")

    prefixes["prefix_length"] = pd.to_numeric(
        prefixes["prefix_length"],
        errors="raise",
    )

    if (prefixes["prefix_length"] <= 0).any():
        raise ValueError("Prefix lengths must be positive.")

    if not np.equal(
        prefixes["prefix_length"],
        np.floor(prefixes["prefix_length"]),
    ).all():
        raise ValueError("Prefix lengths must be integers.")

    prefixes["prefix_length"] = prefixes["prefix_length"].astype(int)
    events["activity"] = events["activity"].astype(str)
    events["timestamp"] = pd.to_datetime(
        events["timestamp"],
        utc=True,
        errors="raise",
    )
    prefixes["prefix_end_time"] = pd.to_datetime(
        prefixes["prefix_end_time"],
        utc=True,
        errors="raise",
    )

    events = events.sort_values(
        ["case_id", "timestamp"]
    ).reset_index(drop=True)

    activity_sequences = {}
    case_timestamps = {}

    for case_id, case_events in events.groupby(
        "case_id",
        sort=False,
    ):
        activity_sequences[case_id] = case_events[
            "activity"
        ].to_numpy()
        case_timestamps[case_id] = pd.DatetimeIndex(
            case_events["timestamp"]
        )

    activity_names = sorted(
        set(events["activity"]) - OUTCOME_ACTIVITIES
    )
    activity_columns = {
        activity: (
            "prefix_activity_count_"
            + re.sub(r"[^A-Za-z0-9_]+", "_", activity.strip()).strip("_")
        )
        for activity in activity_names
    }

    if len(set(activity_columns.values())) != len(activity_columns):
        raise ValueError(
            "Activity names produce duplicate feature-column names."
        )

    activity_counts = np.zeros(
        (len(prefixes), len(activity_names)),
        dtype=np.int16,
    )
    activity_positions = {
        activity: position
        for position, activity in enumerate(activity_names)
    }

    for case_id, row_positions in prefixes.groupby(
        "case_id",
        sort=False,
    ).indices.items():
        if case_id not in activity_sequences:
            raise ValueError(f"Prefix case not found in events: {case_id}")

        sequence = activity_sequences[case_id]
        timestamps = case_timestamps[case_id]
        ordered_positions = sorted(
            row_positions,
            key=lambda position: prefixes.at[
                position,
                "prefix_length",
            ],
        )

        counts = Counter()
        previous_length = 0

        for position in ordered_positions:
            prefix_length = int(
                prefixes.at[position, "prefix_length"]
            )

            if prefix_length > len(sequence):
                raise ValueError(
                    f"Prefix length exceeds event count for case {case_id}."
                )

            if timestamps[prefix_length - 1] != prefixes.at[
                position,
                "prefix_end_time",
            ]:
                raise ValueError(
                    f"Prefix end time does not match observed events for "
                    f"case {case_id}, prefix {prefix_length}."
                )

            counts.update(
                sequence[previous_length:prefix_length]
            )
            previous_length = prefix_length

            for activity, feature_position in activity_positions.items():
                activity_counts[position, feature_position] = counts.get(
                    activity,
                    0,
                )

    result = prefixes[["case_id", "prefix_length"]].copy()

    count_features = pd.DataFrame(
        activity_counts,
        columns=[
            activity_columns[activity]
            for activity in activity_names
        ],
        index=result.index,
    )

    timestamps = prefixes["prefix_end_time"]
    hour_of_day = (
        timestamps.dt.hour
        + timestamps.dt.minute / 60
        + timestamps.dt.second / 3600
    )
    weekday = timestamps.dt.day_of_week
    month = timestamps.dt.month - 1

    calendar_features = pd.DataFrame({
        "calendar_year": timestamps.dt.year,
        "calendar_hour_sin": np.sin(2 * np.pi * hour_of_day / 24),
        "calendar_hour_cos": np.cos(2 * np.pi * hour_of_day / 24),
        "calendar_weekday_sin": np.sin(2 * np.pi * weekday / 7),
        "calendar_weekday_cos": np.cos(2 * np.pi * weekday / 7),
        "calendar_month_sin": np.sin(2 * np.pi * month / 12),
        "calendar_month_cos": np.cos(2 * np.pi * month / 12),
    }, index=result.index)

    event_times_ns = (
        pd.DatetimeIndex(events["timestamp"])
        .tz_convert("UTC")
        .tz_localize(None)
        .to_numpy(dtype="datetime64[ns]")
        .astype(np.int64)
    )
    event_times_ns.sort()
    cutoff_times_ns = (
        pd.DatetimeIndex(timestamps)
        .tz_convert("UTC")
        .tz_localize(None)
        .to_numpy(dtype="datetime64[ns]")
        .astype(np.int64)
    )

    def events_in_recent_window(hours: int) -> np.ndarray:
        window_ns = pd.Timedelta(hours=hours).value
        window_start = np.searchsorted(
            event_times_ns,
            cutoff_times_ns - window_ns,
            side="right",
        )
        # Equal-time events have no reliable order relative to the prefix.
        window_end = np.searchsorted(
            event_times_ns,
            cutoff_times_ns,
            side="left",
        )
        return window_end - window_start

    workload_features = pd.DataFrame({
        "workload_events_last_24h": events_in_recent_window(24),
        "workload_events_last_7d": events_in_recent_window(24 * 7),
    }, index=result.index)

    return pd.concat(
        [
            result,
            count_features,
            calendar_features,
            workload_features,
        ],
        axis=1,
    )

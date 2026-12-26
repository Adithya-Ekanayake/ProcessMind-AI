from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from xgboost import XGBRegressor

from src.feature_engineering.prediction_time_features import (
    build_prediction_time_features,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
REPORT_DIR = PROJECT_ROOT / "reports" / "evaluation"

TARGET = "observed_remaining_time_hours"
WAITING_FEATURES = [
    "maximum_waiting_hours",
    "average_waiting_hours",
    "waiting_periods_over_7_days",
    "waiting_periods_over_14_days",
    "waiting_after_incomplete_files_hours",
    "waiting_after_offers_hours",
]
MODEL_C_WAITING_FEATURES = [
    "waiting_after_offers_hours",
    "maximum_waiting_hours",
]
ELAPSED_FEATURES = [
    "elapsed_time_hours",
    "average_time_per_event_hours",
    "time_since_previous_activity_hours",
    "average_time_between_events_hours",
]


def _assert_dataset_matches(
    expected: pd.DataFrame,
    observed: pd.DataFrame,
    name: str,
) -> None:
    if list(expected.columns) != list(observed.columns):
        raise ValueError(f"{name} feature columns do not match.")

    if expected.shape != observed.shape:
        raise ValueError(f"{name} rows do not match the chronological split.")

    if not np.allclose(
        expected.to_numpy(dtype=float),
        observed.to_numpy(dtype=float),
        rtol=1e-10,
        atol=1e-8,
    ):
        raise ValueError(
            f"{name} does not match the reconstructed canonical split."
        )


def load_canonical_split():
    modeling = pd.read_csv(DATA_DIR / "final_modeling_dataset.csv")
    process_features = pd.read_csv(
        DATA_DIR / "process_features.csv",
        usecols=["case_id", "prefix_length", "current_activity"],
    )
    targets = pd.read_csv(
        DATA_DIR / "remaining_time_dataset.csv",
        usecols=[
            "case_id",
            "prefix_length",
            TARGET,
        ],
    )
    cases = pd.read_csv(
        DATA_DIR / "case_level_dataset.csv",
        usecols=[
            "case:concept:name",
            "start_time",
            "total_events",
        ],
    ).rename(
        columns={"case:concept:name": "case_id"}
    )

    keys = process_features.merge(
        targets,
        on=["case_id", "prefix_length"],
        how="inner",
        validate="one_to_one",
    )
    keys = keys.merge(
        cases[["case_id", "total_events"]],
        on="case_id",
        how="left",
        validate="many_to_one",
    )
    keys = keys[
        (keys["total_events"] > keys["prefix_length"])
        & (keys[TARGET] > 0)
    ].reset_index(drop=True)

    if len(keys) != len(modeling):
        raise ValueError(
            "Reconstructed case-prefix keys do not match the modeling data."
        )

    if not np.array_equal(
        keys["prefix_length"].to_numpy(),
        modeling["prefix_length"].to_numpy(),
    ):
        raise ValueError(
            "Reconstructed prefix order does not match the modeling data."
        )

    if not np.allclose(
        keys[TARGET].to_numpy(dtype=float),
        modeling[TARGET].to_numpy(dtype=float),
        rtol=1e-10,
        atol=1e-8,
    ):
        raise ValueError(
            "Reconstructed targets do not match the modeling data."
        )

    rows = modeling.copy()
    rows.insert(0, "case_id", keys["case_id"].to_numpy())
    rows.insert(1, "current_activity", keys["current_activity"].to_numpy())
    rows = rows.merge(
        cases[["case_id", "start_time"]],
        on="case_id",
        how="left",
        validate="many_to_one",
        sort=False,
    )
    rows["start_time"] = pd.to_datetime(
        rows["start_time"],
        utc=True,
        errors="raise",
    )

    if rows["start_time"].isna().any():
        raise ValueError("Missing case start times detected.")

    case_order = (
        rows[["case_id", "start_time"]]
        .drop_duplicates()
        .sort_values(["start_time", "case_id"])
        .reset_index(drop=True)
    )
    original_split = int(len(case_order) * 0.80)
    original_train_cases = set(
        case_order.iloc[:original_split]["case_id"]
    )
    test_cases = set(
        case_order.iloc[original_split:]["case_id"]
    )
    training_case_order = (
        case_order[
            case_order["case_id"].isin(original_train_cases)
        ]
        .reset_index(drop=True)
    )
    validation_split = int(len(training_case_order) * 0.80)
    train_cases = set(
        training_case_order.iloc[:validation_split]["case_id"]
    )
    validation_cases = set(
        training_case_order.iloc[validation_split:]["case_id"]
    )

    if (
        train_cases & validation_cases
        or train_cases & test_cases
        or validation_cases & test_cases
    ):
        raise ValueError("Case overlap detected between chronological splits.")

    train_mask = rows["case_id"].isin(train_cases).to_numpy()
    validation_mask = rows["case_id"].isin(validation_cases).to_numpy()
    base_columns = list(modeling.columns)

    for split_name, mask, filename in [
        ("Training", train_mask, "train_dataset.csv"),
        ("Validation", validation_mask, "validation_dataset.csv"),
    ]:
        stored = pd.read_csv(DATA_DIR / filename)
        expected = (
            rows.loc[mask, base_columns]
            .reset_index(drop=True)
        )
        _assert_dataset_matches(expected, stored, split_name)

    return {
        "modeling": modeling,
        "rows": rows,
        "train_mask": train_mask,
        "validation_mask": validation_mask,
        "train_cases": train_cases,
        "validation_cases": validation_cases,
        "test_cases": test_cases,
        "base_columns": [
            column for column in modeling.columns if column != TARGET
        ],
    }


def load_prediction_time_features(rows: pd.DataFrame) -> pd.DataFrame:
    keys = rows[["case_id", "prefix_length"]].reset_index(drop=True)

    prefix_times = pd.read_csv(
        DATA_DIR / "prefix_dataset.csv",
        usecols=[
            "case_id",
            "prefix_length",
            "prefix_end_time",
        ],
    )
    prefixes = keys.merge(
        prefix_times,
        on=["case_id", "prefix_length"],
        how="left",
        validate="one_to_one",
        sort=False,
    )

    if prefixes["prefix_end_time"].isna().any():
        raise ValueError("Missing prefix end times detected.")

    event_log = pd.read_csv(
        DATA_DIR / "event_log_clean.csv",
        usecols=[
            "case:concept:name",
            "concept:name",
            "time:timestamp",
        ],
    ).rename(
        columns={
            "case:concept:name": "case_id",
            "concept:name": "activity",
            "time:timestamp": "timestamp",
        }
    )

    prediction_features = build_prediction_time_features(
        event_log,
        prefixes,
    )

    if not keys.equals(
        prediction_features[["case_id", "prefix_length"]]
    ):
        raise ValueError(
            "Generated features are not aligned to the modeling rows."
        )

    waiting = pd.read_csv(
        DATA_DIR / "waiting_time_features.csv",
        usecols=["case_id", "prefix_length"] + WAITING_FEATURES,
    )
    if waiting.duplicated(
        subset=["case_id", "prefix_length"]
    ).any():
        raise ValueError("Duplicate waiting-feature keys detected.")

    waiting = keys.merge(
        waiting,
        on=["case_id", "prefix_length"],
        how="left",
        validate="one_to_one",
        sort=False,
    )

    if waiting[WAITING_FEATURES].isna().any().any():
        raise ValueError("Missing waiting-time features detected.")

    return pd.concat(
        [
            waiting[WAITING_FEATURES].reset_index(drop=True),
            prediction_features.drop(
                columns=["case_id", "prefix_length"]
            ).reset_index(drop=True),
        ],
        axis=1,
    )


def _validation_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> dict:
    return {
        "validation_mae_hours": mean_absolute_error(
            actual,
            predicted,
        ),
        "validation_rmse_hours": mean_squared_error(
            actual,
            predicted,
        ) ** 0.5,
        "validation_r2": r2_score(actual, predicted),
    }


def _mae_in_hours(
    actual_log_target: np.ndarray,
    predicted_log_target: np.ndarray,
) -> float:
    actual_hours = np.expm1(actual_log_target)
    predicted_hours = np.expm1(predicted_log_target)
    return float(
        np.mean(np.abs(actual_hours - predicted_hours))
    )


def _build_experiments(
    base_columns: list[str],
    additional_columns: list[str],
) -> list[dict]:
    activity_columns = [
        column
        for column in base_columns
        if column.startswith("activity_")
    ]
    activity_count_columns = [
        column
        for column in additional_columns
        if column.startswith("prefix_activity_count_")
    ]
    calendar_columns = [
        column
        for column in additional_columns
        if column.startswith("calendar_")
    ]
    workload_columns = [
        column
        for column in additional_columns
        if column.startswith("workload_")
    ]
    all_waiting_columns = [
        column
        for column in additional_columns
        if column in WAITING_FEATURES
    ]
    expanded_columns = (
        base_columns
        + all_waiting_columns
        + activity_count_columns
        + calendar_columns
        + workload_columns
    )

    return [
        {
            "name": "xgb_base_squared",
            "features": base_columns,
            "objective": "reg:squarederror",
            "target_transform": "identity",
        },
        {
            "name": "xgb_without_elapsed",
            "features": [
                column
                for column in base_columns
                if column not in ELAPSED_FEATURES
            ],
            "objective": "reg:squarederror",
            "target_transform": "identity",
        },
        {
            "name": "xgb_without_last_activity",
            "features": [
                column
                for column in base_columns
                if column not in activity_columns
            ],
            "objective": "reg:squarederror",
            "target_transform": "identity",
        },
        {
            "name": "xgb_plus_activity_counts",
            "features": base_columns + activity_count_columns,
            "objective": "reg:squarederror",
            "target_transform": "identity",
        },
        {
            "name": "xgb_plus_calendar",
            "features": base_columns + calendar_columns,
            "objective": "reg:squarederror",
            "target_transform": "identity",
        },
        {
            "name": "xgb_plus_workload",
            "features": base_columns + workload_columns,
            "objective": "reg:squarederror",
            "target_transform": "identity",
        },
        {
            "name": "xgb_plus_model_c_waiting",
            "features": base_columns + MODEL_C_WAITING_FEATURES,
            "objective": "reg:squarederror",
            "target_transform": "identity",
        },
        {
            "name": "xgb_plus_all_waiting",
            "features": base_columns + all_waiting_columns,
            "objective": "reg:squarederror",
            "target_transform": "identity",
        },
        {
            "name": "xgb_expanded_squared",
            "features": expanded_columns,
            "objective": "reg:squarederror",
            "target_transform": "identity",
        },
        {
            "name": "xgb_base_mae",
            "features": base_columns,
            "objective": "reg:absoluteerror",
            "target_transform": "identity",
        },
        {
            "name": "xgb_base_log_target",
            "features": base_columns,
            "objective": "reg:squarederror",
            "target_transform": "log1p",
        },
        {
            "name": "xgb_expanded_mae",
            "features": expanded_columns,
            "objective": "reg:absoluteerror",
            "target_transform": "identity",
        },
        {
            "name": "xgb_expanded_log_target",
            "features": expanded_columns,
            "objective": "reg:squarederror",
            "target_transform": "log1p",
        },
    ]


def _prefix_metrics(
    model_name: str,
    actual: np.ndarray,
    predicted: np.ndarray,
    prefix_lengths: np.ndarray,
    case_ids: np.ndarray,
) -> list[dict]:
    rows = []
    for prefix_length in sorted(np.unique(prefix_lengths)):
        mask = prefix_lengths == prefix_length
        rows.append({
            "model": model_name,
            "prefix_length": int(prefix_length),
            "observations": int(mask.sum()),
            "unique_cases": int(pd.Series(case_ids[mask]).nunique()),
            "mae_hours": mean_absolute_error(
                actual[mask],
                predicted[mask],
            ),
            "rmse_hours": mean_squared_error(
                actual[mask],
                predicted[mask],
            ) ** 0.5,
        })
    return rows


def main() -> None:
    split = load_canonical_split()
    rows = split["rows"]
    modeling = split["modeling"]
    train_mask = split["train_mask"]
    validation_mask = split["validation_mask"]
    base_columns = split["base_columns"]

    train_target = modeling.loc[train_mask, TARGET].to_numpy(dtype=float)
    validation_target = modeling.loc[
        validation_mask,
        TARGET,
    ].to_numpy(dtype=float)
    train_rows = rows.loc[train_mask].reset_index(drop=True)
    validation_rows = rows.loc[validation_mask].reset_index(drop=True)

    if (train_target <= 0).any() or (validation_target <= 0).any():
        raise ValueError("Remaining-time targets must be positive.")

    additional_features = load_prediction_time_features(rows)
    all_features = pd.concat(
        [
            modeling[base_columns].reset_index(drop=True),
            additional_features.reset_index(drop=True),
        ],
        axis=1,
    )

    if not all_features.columns.is_unique:
        raise ValueError("Duplicate feature names detected.")

    train_features = all_features.loc[train_mask].reset_index(drop=True)
    validation_features = all_features.loc[
        validation_mask
    ].reset_index(drop=True)

    for name, feature_data in [
        ("Training", train_features),
        ("Validation", validation_features),
    ]:
        if not np.isfinite(feature_data.to_numpy(dtype=float)).all():
            raise ValueError(f"{name} features contain invalid values.")

    global_median = float(np.median(train_target))
    activity_medians = (
        pd.DataFrame({
            "current_activity": train_rows["current_activity"],
            TARGET: train_target,
        })
        .groupby("current_activity")[TARGET]
        .median()
    )
    activity_prediction = (
        validation_rows["current_activity"]
        .map(activity_medians)
        .fillna(global_median)
        .to_numpy(dtype=float)
    )

    results = []
    predictions_by_model = {}
    prefix_rows = []

    baseline_predictions = {
        "baseline_training_median": np.full(
            len(validation_target),
            global_median,
        ),
        "baseline_current_activity_median": activity_prediction,
    }

    for name, predictions in baseline_predictions.items():
        metrics = _validation_metrics(
            validation_target,
            predictions,
        )
        results.append({
            "model": name,
            "objective": "median",
            "target_transform": "identity",
            "features": 0,
            "best_iteration": None,
            **metrics,
        })
        predictions_by_model[name] = predictions

    experiments = _build_experiments(
        base_columns,
        list(additional_features.columns),
    )

    for experiment in experiments:
        name = experiment["name"]
        feature_columns = experiment["features"]
        target_transform = experiment["target_transform"]
        objective = experiment["objective"]

        if not feature_columns:
            raise ValueError(f"{name} has no features.")

        y_train = train_target
        y_validation = validation_target
        if target_transform == "log1p":
            y_train = np.log1p(train_target)
            y_validation = np.log1p(validation_target)

        model = XGBRegressor(
            objective=objective,
            n_estimators=500,
            learning_rate=0.05,
            max_depth=6,
            min_child_weight=5,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=-1,
            tree_method="hist",
            eval_metric=(
                _mae_in_hours
                if target_transform == "log1p"
                else "mae"
            ),
            early_stopping_rounds=30,
        )
        model.fit(
            train_features[feature_columns],
            y_train,
            eval_set=[
                (
                    validation_features[feature_columns],
                    y_validation,
                )
            ],
            verbose=False,
        )

        predictions = model.predict(
            validation_features[feature_columns]
        )
        if target_transform == "log1p":
            predictions = np.maximum(np.expm1(predictions), 0)

        metrics = _validation_metrics(
            validation_target,
            predictions,
        )
        results.append({
            "model": name,
            "objective": objective,
            "target_transform": target_transform,
            "features": len(feature_columns),
            "best_iteration": int(model.best_iteration),
            **metrics,
        })
        predictions_by_model[name] = predictions

    validation_prefixes = validation_rows[
        "prefix_length"
    ].to_numpy(dtype=int)
    validation_case_ids = validation_rows["case_id"].to_numpy()

    for model_name, predictions in predictions_by_model.items():
        prefix_rows.extend(
            _prefix_metrics(
                model_name,
                validation_target,
                predictions,
                validation_prefixes,
                validation_case_ids,
            )
        )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path = REPORT_DIR / "phase1_validation_metrics.csv"
    prefix_path = REPORT_DIR / "phase1_validation_by_prefix.csv"

    results_df = pd.DataFrame(results).sort_values(
        "validation_mae_hours"
    ).reset_index(drop=True)
    prefix_df = pd.DataFrame(prefix_rows)

    results_df.to_csv(metrics_path, index=False)
    prefix_df.to_csv(prefix_path, index=False)
    selected_model = results_df.iloc[0]["model"]

    print("Case split verified:")
    print(
        f"train={len(split['train_cases'])}, "
        f"validation={len(split['validation_cases'])}, "
        f"test={len(split['test_cases'])}, "
        "case overlap=0"
    )
    print("Rows used:")
    print(
        f"train={int(train_mask.sum())}, "
        f"validation={int(validation_mask.sum())}"
    )
    print("\nValidation results, sorted by MAE:")
    print(results_df.to_string(index=False))
    print(
        f"\nPrefix-length results for current-activity baseline, "
        f"base model, and validation winner ({selected_model}):"
    )
    print(
        prefix_df[
            prefix_df["model"].isin([
                "baseline_current_activity_median",
                "xgb_base_squared",
                selected_model,
            ])
        ].sort_values(
            ["prefix_length", "mae_hours"]
        ).to_string(index=False)
    )
    print(f"\nSaved: {metrics_path}")
    print(f"Saved: {prefix_path}")
    print(
        "\nThe test dataset was not loaded or used for model selection."
    )


if __name__ == "__main__":
    main()

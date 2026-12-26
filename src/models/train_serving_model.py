import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from src.models.run_validation_experiments import (
    load_canonical_split,
    load_prediction_time_features,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports" / "evaluation"

TARGET = "observed_remaining_time_hours"
SELECTED_MODEL = "xgb_expanded_log_target"
WAITING_FEATURES = [
    "maximum_waiting_hours",
    "average_waiting_hours",
    "waiting_periods_over_7_days",
    "waiting_periods_over_14_days",
    "waiting_after_incomplete_files_hours",
    "waiting_after_offers_hours",
]


def main() -> None:
    validation_metrics_path = (
        REPORT_DIR / "phase1_validation_metrics.csv"
    )
    if not validation_metrics_path.exists():
        raise FileNotFoundError(
            "Run src.models.run_validation_experiments before "
            "training the serving model."
        )

    validation_metrics = pd.read_csv(validation_metrics_path)
    selected_rows = validation_metrics[
        validation_metrics["model"] == SELECTED_MODEL
    ]
    if len(selected_rows) != 1:
        raise ValueError(
            f"Expected one validation result for {SELECTED_MODEL}."
        )

    selected_result = selected_rows.iloc[0]
    if selected_result["model"] != validation_metrics.iloc[0]["model"]:
        raise ValueError(
            f"{SELECTED_MODEL} is no longer the validation-MAE winner. "
            "Review Phase 1 results before training a serving model."
        )

    best_iteration = int(selected_result["best_iteration"])
    if best_iteration < 0:
        raise ValueError("The selected validation iteration is invalid.")

    split = load_canonical_split()
    rows = split["rows"]
    modeling = split["modeling"]
    additional_features = load_prediction_time_features(rows)

    activity_count_features = [
        column
        for column in additional_features.columns
        if column.startswith("prefix_activity_count_")
    ]
    calendar_features = [
        column
        for column in additional_features.columns
        if column.startswith("calendar_")
    ]
    workload_features = [
        column
        for column in additional_features.columns
        if column.startswith("workload_")
    ]
    feature_names = (
        split["base_columns"]
        + WAITING_FEATURES
        + activity_count_features
        + calendar_features
        + workload_features
    )

    feature_matrix = pd.concat(
        [
            modeling[split["base_columns"]].reset_index(drop=True),
            additional_features.reset_index(drop=True),
        ],
        axis=1,
    )
    if not feature_matrix.columns.is_unique:
        raise ValueError("Duplicate serving feature names detected.")

    if list(feature_matrix.columns) != feature_names:
        raise ValueError(
            "Serving feature order differs from the selected model schema."
        )

    values = feature_matrix.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Serving features contain invalid values.")

    training_cases = split["train_cases"] | split["validation_cases"]
    training_mask = rows["case_id"].isin(training_cases).to_numpy()
    training_features = feature_matrix.loc[training_mask].reset_index(
        drop=True
    )
    training_target = np.log1p(
        modeling.loc[training_mask, TARGET].to_numpy(dtype=float)
    )

    if training_features.empty:
        raise ValueError("No rows available for final model training.")

    validation_candidates = [
        {
            "model": str(row["model"]),
            "features": int(row["features"]),
            "validation_mae_hours": float(
                row["validation_mae_hours"]
            ),
            "validation_rmse_hours": float(
                row["validation_rmse_hours"]
            ),
            "validation_r2": float(row["validation_r2"]),
        }
        for _, row in validation_metrics[
            validation_metrics["model"].str.startswith("xgb_")
        ].sort_values("validation_mae_hours").iterrows()
    ]
    baselines = [
        {
            "model": str(row["model"]),
            "validation_mae_hours": float(
                row["validation_mae_hours"]
            ),
        }
        for _, row in validation_metrics[
            validation_metrics["model"].str.startswith("baseline_")
        ].iterrows()
    ]

    model = XGBRegressor(
        objective="reg:squarederror",
        n_estimators=best_iteration + 1,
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
    )
    model.fit(training_features, training_target, verbose=False)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODEL_DIR / "processmind_remaining_time.json"
    manifest_path = MODEL_DIR / "processmind_model_manifest.json"
    feature_cache_path = DATA_DIR / "prediction_features.csv"

    model.save_model(model_path)
    feature_cache = pd.concat(
        [
            rows[["case_id", "prefix_length"]]
            .rename(columns={"prefix_length": "case_prefix_length"})
            .reset_index(drop=True),
            feature_matrix.reset_index(drop=True),
        ],
        axis=1,
    )
    if feature_cache.duplicated(
        subset=["case_id", "case_prefix_length"]
    ).any():
        raise ValueError("Duplicate case-prefix feature rows detected.")
    feature_cache.to_csv(feature_cache_path, index=False)

    manifest = {
        "model_name": SELECTED_MODEL,
        "objective": "reg:squarederror",
        "target_transform": "log1p",
        "output_unit": "hours",
        "best_iteration": best_iteration,
        "n_estimators": best_iteration + 1,
        "selection_metric": "validation_mae_hours",
        "validation_mae_hours": float(
            selected_result["validation_mae_hours"]
        ),
        "validation_metrics": {
            "mae_hours": float(
                selected_result["validation_mae_hours"]
            ),
            "rmse_hours": float(
                selected_result["validation_rmse_hours"]
            ),
            "r2": float(selected_result["validation_r2"]),
        },
        "baselines": baselines,
        "validation_candidates": validation_candidates,
        "limitations": [
            "The winning validation score was selected among multiple candidates and may be optimistic due to validation-set selection.",
            "The current test split was not used for fitting or selection; prior test-set comparisons may have made historical scores optimistic.",
            "The historical Model C score used 31,009 experimental observations; the current canonical test split has 44,728 rows and is not directly comparable.",
            "Predictions are limited to eligible local-log cases at the model's supported prefix lengths; arbitrary new event streams are not accepted.",
        ],
        "feature_names": feature_names,
        "feature_count": len(feature_names),
        "training_cases": len(training_cases),
        "training_rows": int(training_mask.sum()),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print(f"Selected model: {SELECTED_MODEL}")
    print(f"Validation MAE: {manifest['validation_mae_hours']:.2f} hours")
    print(
        f"Final fit: {manifest['training_rows']} rows from "
        f"{manifest['training_cases']} train+validation cases"
    )
    print(f"Model: {model_path}")
    print(f"Manifest: {manifest_path}")
    print(f"Prediction feature cache: {feature_cache_path}")
    print("The test split was not used for fitting.")


if __name__ == "__main__":
    main()

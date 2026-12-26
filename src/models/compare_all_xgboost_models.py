
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PREDICTION_FILES = {
    "Original_XGBoost": (
        PROJECT_ROOT / "data" / "processed" / "xgboost_predictions.csv"
    ),
    "Model_A_All_Six": (
        PROJECT_ROOT / "data" / "processed" / "model_a_all_six_predictions.csv"
    ),
    "Model_B_Offers_Only": (
        PROJECT_ROOT / "data" / "processed" / "model_b_offers_only_predictions.csv"
    ),
    "Model_C_Offers_Maximum": (
        PROJECT_ROOT / "data" / "processed" / "model_c_offers_maximum_predictions.csv"
    ),
}

OUTPUT_DIR = PROJECT_ROOT / "reports" / "evaluation"

HOURS_PER_DAY = 24


def load_predictions(model_name, file_path):
    print(f"\nLoading {model_name}...")

    if not file_path.exists():
        raise FileNotFoundError(f"Missing prediction file: {file_path}")

    df = pd.read_csv(file_path)

    required_columns = {
        "actual_remaining_time_hours",
        "predicted_remaining_time_hours",
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"{model_name} is missing columns: {missing_columns}"
        )

    actual = df["actual_remaining_time_hours"].to_numpy(dtype=float)
    predicted = df["predicted_remaining_time_hours"].to_numpy(dtype=float)

    if len(actual) == 0:
        raise ValueError(f"{model_name} contains no predictions.")

    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError(f"{model_name} contains invalid prediction values.")

    return actual, predicted


def calculate_metrics(actual, predicted):
    errors = predicted - actual
    absolute_errors = np.abs(errors)

    mae = np.mean(absolute_errors)
    rmse = np.sqrt(np.mean(errors ** 2))

    ss_res = np.sum(errors ** 2)
    ss_tot = np.sum((actual - np.mean(actual)) ** 2)

    r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else np.nan

    return {
        "MAE_hours": mae,
        "MAE_days": mae / HOURS_PER_DAY,
        "RMSE_hours": rmse,
        "RMSE_days": rmse / HOURS_PER_DAY,
        "R2": r2,
        "Mean_Error_hours": np.mean(errors),
        "Overestimates": int(np.sum(errors > 0)),
        "Underestimates": int(np.sum(errors < 0)),
        "Exact_Predictions": int(np.sum(errors == 0)),
    }


def main():
    print("=" * 70)
    print("COMPARISON OF ALL XGBOOST MODELS")
    print("=" * 70)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------
    # 1. Load predictions
    # --------------------------------------------------

    print("\n1. Loading prediction files...")

    predictions = {}

    for model_name, file_path in PREDICTION_FILES.items():
        predictions[model_name] = load_predictions(model_name, file_path)

    # --------------------------------------------------
    # 2. Verify test observations
    # --------------------------------------------------

    print("\n2. Verifying test observations...")

    reference_actual = np.sort(
        predictions["Original_XGBoost"][0]
    )

    for model_name, (actual, predicted) in predictions.items():

        if len(actual) != len(reference_actual):
            raise ValueError(
                f"{model_name} has a different number of test observations."
            )

        sorted_actual = np.sort(actual)

        if not np.allclose(
            reference_actual,
            sorted_actual,
            rtol=1e-9,
            atol=1e-6
        ):
            raise ValueError(
                f"{model_name} does not contain the same actual target values."
            )

        print(f"{model_name}: {len(actual)} observations verified.")

    print("\nAll models have matching test target distributions.")

    # --------------------------------------------------
    # 3. Calculate overall metrics
    # --------------------------------------------------

    print("\n3. Calculating overall performance...")

    results = []

    for model_name, (actual, predicted) in predictions.items():

        metrics = calculate_metrics(actual, predicted)

        metrics["model"] = model_name
        metrics["test_observations"] = len(actual)

        results.append(metrics)

    results_df = pd.DataFrame(results)

    results_df = results_df[
        [
            "model",
            "test_observations",
            "MAE_hours",
            "MAE_days",
            "RMSE_hours",
            "RMSE_days",
            "R2",
            "Mean_Error_hours",
            "Overestimates",
            "Underestimates",
            "Exact_Predictions",
        ]
    ]

    results_df = results_df.sort_values(
        by="MAE_hours"
    ).reset_index(drop=True)

    results_path = OUTPUT_DIR / "all_xgboost_models_comparison.csv"

    results_df.to_csv(results_path, index=False)

    print("\n========== OVERALL MODEL COMPARISON ==========")
    print(results_df.to_string(index=False))

    # --------------------------------------------------
    # 4. Compare performance by actual remaining time
    # --------------------------------------------------

    print("\n4. Comparing performance by remaining-time range...")

    range_results = []

    for model_name, (actual, predicted) in predictions.items():

        errors = predicted - actual
        absolute_errors = np.abs(errors)

        ranges = [
            ("0-7 days", actual <= 7 * HOURS_PER_DAY),
            (
                "7-14 days",
                (actual > 7 * HOURS_PER_DAY)
                & (actual <= 14 * HOURS_PER_DAY),
            ),
            (
                "14-30 days",
                (actual > 14 * HOURS_PER_DAY)
                & (actual <= 30 * HOURS_PER_DAY),
            ),
            ("30+ days", actual > 30 * HOURS_PER_DAY),
        ]

        for range_name, mask in ranges:

            if not np.any(mask):
                continue

            range_results.append({
                "model": model_name,
                "remaining_time_range": range_name,
                "observations": int(np.sum(mask)),
                "MAE_hours": np.mean(absolute_errors[mask]),
                "MAE_days": np.mean(absolute_errors[mask]) / HOURS_PER_DAY,
                "RMSE_hours": np.sqrt(np.mean(errors[mask] ** 2)),
                "Mean_Error_hours": np.mean(errors[mask]),
            })

    range_df = pd.DataFrame(range_results)

    range_path = OUTPUT_DIR / "all_xgboost_models_by_range.csv"

    range_df.to_csv(range_path, index=False)

    print("\n========== PERFORMANCE BY REMAINING-TIME RANGE ==========")
    print(
        range_df.sort_values(
            ["remaining_time_range", "MAE_hours"]
        ).to_string(index=False)
    )

    # --------------------------------------------------
    # 5. Compare Model C against the original model
    # --------------------------------------------------

    print("\n5. Comparing Model C against the original model...")

    original_actual, original_predicted = predictions["Original_XGBoost"]
    model_c_actual, model_c_predicted = predictions["Model_C_Offers_Maximum"]

    # Match observations by actual target and occurrence number.
    # This supports aggregate error-count comparison, but does not
    # identify the same case/prefix when actual targets are duplicated.

    original_df = pd.DataFrame({
        "actual": original_actual,
        "original_prediction": original_predicted,
    })

    model_c_df = pd.DataFrame({
        "actual": model_c_actual,
        "model_c_prediction": model_c_predicted,
    })

    original_df = original_df.sort_values(
        ["actual", "original_prediction"]
    ).reset_index(drop=True)

    model_c_df = model_c_df.sort_values(
        ["actual", "model_c_prediction"]
    ).reset_index(drop=True)

    # Compare sorted error distributions rather than claiming
    # individual case-level improvement.
    original_absolute_errors = np.sort(
        np.abs(original_predicted - original_actual)
    )

    model_c_absolute_errors = np.sort(
        np.abs(model_c_predicted - model_c_actual)
    )

    comparison = pd.DataFrame({
        "metric": [
            "MAE improvement",
            "RMSE improvement",
            "R2 improvement",
        ],
        "value": [
            (
                calculate_metrics(original_actual, original_predicted)["MAE_hours"]
                - calculate_metrics(model_c_actual, model_c_predicted)["MAE_hours"]
            ),
            (
                calculate_metrics(original_actual, original_predicted)["RMSE_hours"]
                - calculate_metrics(model_c_actual, model_c_predicted)["RMSE_hours"]
            ),
            (
                calculate_metrics(model_c_actual, model_c_predicted)["R2"]
                - calculate_metrics(original_actual, original_predicted)["R2"]
            ),
        ],
    })

    print("\nModel C vs Original:")
    print(comparison.to_string(index=False))

    print(
        "\nSorted absolute-error comparison:",
        f"\nOriginal median absolute error: "
        f"{np.median(original_absolute_errors):.2f} hours",
        f"\nModel C median absolute error: "
        f"{np.median(model_c_absolute_errors):.2f} hours",
    )

    # --------------------------------------------------
    # 6. Save final comparison summary
    # --------------------------------------------------

    summary_path = OUTPUT_DIR / "model_c_vs_original_summary.csv"

    comparison.to_csv(summary_path, index=False)

    print("\n========== GENERATED FILES ==========")
    print(f"Overall comparison: {results_path}")
    print(f"Range comparison: {range_path}")
    print(f"Model C summary: {summary_path}")

    print("\nAll model comparisons completed successfully!")


if __name__ == "__main__":
    main()

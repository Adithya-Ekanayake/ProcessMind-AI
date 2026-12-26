
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT
    / "reports"
    / "evaluation"
    / "full_test_waiting_impact_analysis.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "reports" / "evaluation"
FIGURE_DIR = PROJECT_ROOT / "reports" / "figures"

WAITING_COLUMN = "waiting_after_offers_hours"
SHAP_COLUMN = "waiting_after_offers_shap"

THRESHOLDS = {
    "At least 1 hour": 1,
    "At least 24 hours": 24,
    "At least 7 days": 168,
}


# ============================================================
# MAIN FUNCTION
# ============================================================

def main():

    print("=" * 70)
    print("MEANINGFUL WAITING-TIME PATTERN ANALYSIS")
    print("=" * 70)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # 1. LOAD FULL TEST ANALYSIS
    # --------------------------------------------------------

    print("\n1. Loading full test analysis...")

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_PATH}"
        )

    df = pd.read_csv(INPUT_PATH)

    required_columns = [
        WAITING_COLUMN,
        SHAP_COLUMN,
        "maximum_waiting_hours",
        "predicted_remaining_time_hours",
        "actual_remaining_time_hours",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    print(f"Total test observations: {len(df)}")

    # --------------------------------------------------------
    # 2. CREATE WAITING DURATION IN DAYS
    # --------------------------------------------------------

    print("\n2. Preparing waiting-time measurements...")

    df["waiting_after_offers_days"] = (
        df[WAITING_COLUMN] / 24
    )

    # --------------------------------------------------------
    # 3. ANALYZE DIFFERENT WAITING THRESHOLDS
    # --------------------------------------------------------

    print("\n3. Comparing meaningful waiting thresholds...")

    threshold_results = []
    threshold_datasets = {}

    for threshold_name, threshold_hours in THRESHOLDS.items():

        subset = df[
            df[WAITING_COLUMN] >= threshold_hours
        ].copy()

        threshold_datasets[threshold_name] = subset

        if subset.empty:
            print(f"\n{threshold_name}: No observations found.")
            continue

        result = {
            "threshold": threshold_name,
            "minimum_waiting_hours": threshold_hours,
            "observations": len(subset),
            "percentage_of_test_data": (
                len(subset) / len(df) * 100
            ),
            "average_waiting_hours": (
                subset[WAITING_COLUMN].mean()
            ),
            "median_waiting_hours": (
                subset[WAITING_COLUMN].median()
            ),
            "average_shap": (
                subset[SHAP_COLUMN].mean()
            ),
            "median_shap": (
                subset[SHAP_COLUMN].median()
            ),
            "average_absolute_shap": (
                subset[SHAP_COLUMN].abs().mean()
            ),
            "average_predicted_remaining_hours": (
                subset["predicted_remaining_time_hours"].mean()
            ),
            "average_actual_remaining_hours": (
                subset["actual_remaining_time_hours"].mean()
            ),
            "spearman_waiting_vs_shap": (
                subset[WAITING_COLUMN].corr(
                    subset[SHAP_COLUMN],
                    method="spearman"
                )
            ),
            "spearman_waiting_vs_prediction": (
                subset[WAITING_COLUMN].corr(
                    subset["predicted_remaining_time_hours"],
                    method="spearman"
                )
            ),
            "spearman_waiting_vs_actual": (
                subset[WAITING_COLUMN].corr(
                    subset["actual_remaining_time_hours"],
                    method="spearman"
                )
            ),
        }

        threshold_results.append(result)

        print(f"\n========== {threshold_name.upper()} ==========")

        print(f"Observations: {len(subset)}")

        print(
            f"Percentage of test data: "
            f"{result['percentage_of_test_data']:.2f}%"
        )

        print(
            f"Average waiting: "
            f"{result['average_waiting_hours']:.2f} hours"
        )

        print(
            f"Median waiting: "
            f"{result['median_waiting_hours']:.2f} hours"
        )

        print(
            f"Average SHAP: "
            f"{result['average_shap']:.4f}"
        )

        print(
            f"Average predicted remaining time: "
            f"{result['average_predicted_remaining_hours']:.2f} hours"
        )

        print(
            f"Average actual remaining time: "
            f"{result['average_actual_remaining_hours']:.2f} hours"
        )

        print(
            f"Spearman waiting vs SHAP: "
            f"{result['spearman_waiting_vs_shap']:.4f}"
        )

        print(
            f"Spearman waiting vs prediction: "
            f"{result['spearman_waiting_vs_prediction']:.4f}"
        )

        print(
            f"Spearman waiting vs actual: "
            f"{result['spearman_waiting_vs_actual']:.4f}"
        )

    # --------------------------------------------------------
    # 4. SAVE THRESHOLD COMPARISON
    # --------------------------------------------------------

    print("\n4. Saving threshold comparison...")

    threshold_df = pd.DataFrame(threshold_results)

    threshold_path = (
        OUTPUT_DIR
        / "meaningful_waiting_threshold_comparison.csv"
    )

    threshold_df.to_csv(
        threshold_path,
        index=False
    )

    print("\n========== THRESHOLD COMPARISON ==========")

    print(
        threshold_df.to_string(index=False)
    )

    # --------------------------------------------------------
    # 5. CREATE WAITING DURATION GROUPS
    # --------------------------------------------------------

    print("\n5. Creating practical waiting-duration groups...")

    bins = [
        0,
        1,
        24,
        72,
        168,
        float("inf"),
    ]

    labels = [
        "Below 1 hour",
        "1-24 hours",
        "1-3 days",
        "3-7 days",
        "7+ days",
    ]

    df["waiting_duration_group"] = pd.cut(
        df[WAITING_COLUMN],
        bins=bins,
        labels=labels,
        right=False,
        include_lowest=True
    )

    duration_analysis = (
        df
        .dropna(subset=["waiting_duration_group"])
        .groupby(
            "waiting_duration_group",
            observed=False
        )
        .agg(
            observations=(WAITING_COLUMN, "count"),
            average_waiting_hours=(WAITING_COLUMN, "mean"),
            median_waiting_hours=(WAITING_COLUMN, "median"),
            average_shap=(SHAP_COLUMN, "mean"),
            median_shap=(SHAP_COLUMN, "median"),
            average_absolute_shap=(
                SHAP_COLUMN,
                lambda values: values.abs().mean()
            ),
            average_predicted_remaining_hours=(
                "predicted_remaining_time_hours",
                "mean"
            ),
            average_actual_remaining_hours=(
                "actual_remaining_time_hours",
                "mean"
            ),
        )
        .reset_index()
    )

    print("\n========== WAITING DURATION GROUP ANALYSIS ==========")

    print(
        duration_analysis.to_string(index=False)
    )

    duration_path = (
        OUTPUT_DIR
        / "meaningful_waiting_duration_groups.csv"
    )

    duration_analysis.to_csv(
        duration_path,
        index=False
    )

    # --------------------------------------------------------
    # 6. POSITIVE WAITING CORRELATIONS BY THRESHOLD
    # --------------------------------------------------------

    print("\n6. Calculating correlation matrices...")

    correlation_columns = [
        WAITING_COLUMN,
        SHAP_COLUMN,
        "maximum_waiting_hours",
        "predicted_remaining_time_hours",
        "actual_remaining_time_hours",
    ]

    for threshold_name, subset in threshold_datasets.items():

        if len(subset) < 2:
            continue

        safe_name = (
            threshold_name.lower()
            .replace(" ", "_")
            .replace("+", "plus")
        )

        correlation = subset[
            correlation_columns
        ].corr(method="spearman")

        correlation_path = (
            OUTPUT_DIR
            / f"meaningful_waiting_correlation_{safe_name}.csv"
        )

        correlation.to_csv(correlation_path)

        print(f"\n{threshold_name} correlation matrix:")

        print(correlation.to_string())

    # --------------------------------------------------------
    # 7. WAITING GROUP SHAP PLOT
    # --------------------------------------------------------

    print("\n7. Generating waiting group SHAP plot...")

    plot_data = duration_analysis[
        duration_analysis["observations"] > 0
    ]

    plt.figure(figsize=(11, 6))

    plt.bar(
        plot_data["waiting_duration_group"].astype(str),
        plot_data["average_shap"]
    )

    plt.axhline(
        y=0,
        linestyle="--"
    )

    plt.xlabel("Waiting Duration Group")
    plt.ylabel("Average SHAP Contribution (Hours)")

    plt.title(
        "SHAP Contribution Across Practical Waiting Durations"
    )

    plt.xticks(rotation=20)

    plt.tight_layout()

    shap_plot_path = (
        FIGURE_DIR
        / "meaningful_waiting_duration_shap.png"
    )

    plt.savefig(
        shap_plot_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Saved: {shap_plot_path}")

    # --------------------------------------------------------
    # 8. OBSERVATION COUNT PLOT
    # --------------------------------------------------------

    print("\n8. Generating observation count plot...")

    plt.figure(figsize=(11, 6))

    plt.bar(
        plot_data["waiting_duration_group"].astype(str),
        plot_data["observations"]
    )

    plt.xlabel("Waiting Duration Group")
    plt.ylabel("Number of Observations")

    plt.title(
        "Observation Distribution Across Waiting Durations"
    )

    plt.xticks(rotation=20)

    plt.tight_layout()

    count_plot_path = (
        FIGURE_DIR
        / "meaningful_waiting_duration_counts.png"
    )

    plt.savefig(
        count_plot_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Saved: {count_plot_path}")

    # --------------------------------------------------------
    # 9. SAVE FILTERED DATASETS
    # --------------------------------------------------------

    print("\n9. Saving filtered waiting datasets...")

    for threshold_name, subset in threshold_datasets.items():

        safe_name = (
            threshold_name.lower()
            .replace(" ", "_")
            .replace("+", "plus")
        )

        output_path = (
            OUTPUT_DIR
            / f"waiting_observations_{safe_name}.csv"
        )

        subset.to_csv(
            output_path,
            index=False
        )

        print(f"Saved: {output_path}")

    # --------------------------------------------------------
    # 10. FINAL SUMMARY
    # --------------------------------------------------------

    print("\n========== FINAL SUMMARY ==========")

    print(f"Total observations: {len(df)}")

    for threshold_name, threshold_hours in THRESHOLDS.items():

        count = (
            df[WAITING_COLUMN] >= threshold_hours
        ).sum()

        print(
            f"{threshold_name}: {count} observations"
        )

    print("\n========== GENERATED FILES ==========")

    print(f"Threshold comparison: {threshold_path}")
    print(f"Duration groups: {duration_path}")
    print(f"SHAP plot: {shap_plot_path}")
    print(f"Count plot: {count_plot_path}")

    print(
        "\nMeaningful waiting-time analysis completed successfully!"
    )


# ============================================================
# SCRIPT ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()

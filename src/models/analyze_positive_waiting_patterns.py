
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
    / "model_c_waiting_impact_analysis.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "reports" / "evaluation"
FIGURE_DIR = PROJECT_ROOT / "reports" / "figures"

WAITING_COLUMN = "waiting_after_offers_hours"
SHAP_COLUMN = "waiting_after_offers_shap"

MINIMUM_WAITING_HOURS = 0

NUMBER_OF_GROUPS = 5


# ============================================================
# MAIN FUNCTION
# ============================================================

def main():

    print("=" * 70)
    print("POSITIVE WAITING-TIME PATTERN ANALYSIS")
    print("=" * 70)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # 1. LOAD PREVIOUS ANALYSIS
    # --------------------------------------------------------

    print("\n1. Loading previous waiting-time analysis...")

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

    print(f"Original observations: {len(df)}")

    # --------------------------------------------------------
    # 2. FILTER POSITIVE WAITING OBSERVATIONS
    # --------------------------------------------------------

    print("\n2. Filtering positive waiting observations...")

    positive_df = df[
        df[WAITING_COLUMN] > MINIMUM_WAITING_HOURS
    ].copy()

    zero_count = len(df) - len(positive_df)

    if positive_df.empty:
        raise ValueError(
            "No positive waiting-time observations found."
        )

    positive_df["waiting_after_offers_days"] = (
        positive_df[WAITING_COLUMN] / 24
    )

    print(f"Zero-wait observations: {zero_count}")
    print(f"Positive-wait observations: {len(positive_df)}")

    # --------------------------------------------------------
    # 3. POSITIVE WAITING DESCRIPTIVE STATISTICS
    # --------------------------------------------------------

    print("\n3. Calculating positive waiting statistics...")

    statistics = positive_df[
        [
            WAITING_COLUMN,
            "waiting_after_offers_days",
            "maximum_waiting_hours",
            SHAP_COLUMN,
        ]
    ].describe().T

    print("\n========== POSITIVE WAITING STATISTICS ==========")

    print(statistics.to_string())

    statistics_path = (
        OUTPUT_DIR
        / "positive_waiting_statistics.csv"
    )

    statistics.to_csv(statistics_path)

    # --------------------------------------------------------
    # 4. QUANTILE-BASED WAITING GROUPS
    # --------------------------------------------------------

    print("\n4. Creating quantile-based waiting groups...")

    positive_df["waiting_quantile_group"] = pd.qcut(
        positive_df[WAITING_COLUMN],
        q=NUMBER_OF_GROUPS,
        labels=False,
        duplicates="drop"
    )

    quantile_analysis = (
        positive_df
        .groupby(
            "waiting_quantile_group",
            observed=True
        )
        .agg(
            observations=(WAITING_COLUMN, "count"),
            minimum_waiting_hours=(WAITING_COLUMN, "min"),
            median_waiting_hours=(WAITING_COLUMN, "median"),
            maximum_waiting_hours=(WAITING_COLUMN, "max"),
            average_shap=(SHAP_COLUMN, "mean"),
            median_shap=(SHAP_COLUMN, "median"),
            average_absolute_shap=(
                SHAP_COLUMN,
                lambda values: np.abs(values).mean()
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

    quantile_analysis["minimum_waiting_days"] = (
        quantile_analysis["minimum_waiting_hours"] / 24
    )

    quantile_analysis["median_waiting_days"] = (
        quantile_analysis["median_waiting_hours"] / 24
    )

    quantile_analysis["maximum_waiting_days"] = (
        quantile_analysis["maximum_waiting_hours"] / 24
    )

    print("\n========== QUANTILE-BASED ANALYSIS ==========")

    print(quantile_analysis.to_string(index=False))

    quantile_path = (
        OUTPUT_DIR
        / "positive_waiting_quantile_analysis.csv"
    )

    quantile_analysis.to_csv(
        quantile_path,
        index=False
    )

    # --------------------------------------------------------
    # 5. CORRELATION ANALYSIS
    # --------------------------------------------------------

    print("\n5. Calculating correlations...")

    correlation_columns = [
        WAITING_COLUMN,
        SHAP_COLUMN,
        "maximum_waiting_hours",
        "predicted_remaining_time_hours",
        "actual_remaining_time_hours",
    ]

    correlation = positive_df[
        correlation_columns
    ].corr(method="spearman")

    print("\n========== SPEARMAN CORRELATION ==========")

    print(correlation.to_string())

    correlation_path = (
        OUTPUT_DIR
        / "positive_waiting_correlations.csv"
    )

    correlation.to_csv(correlation_path)

    # --------------------------------------------------------
    # 6. WAITING TIME VS SHAP PLOT
    # --------------------------------------------------------

    print("\n6. Generating waiting-time vs SHAP plot...")

    plt.figure(figsize=(10, 6))

    plt.scatter(
        positive_df[WAITING_COLUMN] / 24,
        positive_df[SHAP_COLUMN],
        alpha=0.4,
        s=20
    )

    plt.axhline(
        y=0,
        linestyle="--"
    )

    plt.xlabel("Waiting After Offers (Days)")
    plt.ylabel("SHAP Contribution (Hours)")
    plt.title(
        "Positive Waiting Time vs SHAP Contribution"
    )

    plt.tight_layout()

    shap_plot_path = (
        FIGURE_DIR
        / "positive_waiting_vs_shap.png"
    )

    plt.savefig(
        shap_plot_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Saved: {shap_plot_path}")

    # --------------------------------------------------------
    # 7. QUANTILE GROUP SHAP PLOT
    # --------------------------------------------------------

    print("\n7. Generating quantile-group SHAP plot...")

    plt.figure(figsize=(10, 6))

    plt.plot(
        quantile_analysis["waiting_quantile_group"],
        quantile_analysis["average_shap"],
        marker="o"
    )

    plt.axhline(
        y=0,
        linestyle="--"
    )

    plt.xlabel("Positive Waiting-Time Quantile Group")
    plt.ylabel("Average SHAP Contribution (Hours)")
    plt.title(
        "Average SHAP Contribution Across Waiting-Time Groups"
    )

    plt.xticks(
        quantile_analysis["waiting_quantile_group"]
    )

    plt.tight_layout()

    quantile_plot_path = (
        FIGURE_DIR
        / "positive_waiting_quantile_shap.png"
    )

    plt.savefig(
        quantile_plot_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Saved: {quantile_plot_path}")

    # --------------------------------------------------------
    # 8. SAVE FILTERED OBSERVATIONS
    # --------------------------------------------------------

    print("\n8. Saving positive waiting observations...")

    positive_path = (
        OUTPUT_DIR
        / "positive_waiting_observations.csv"
    )

    positive_df.to_csv(
        positive_path,
        index=False
    )

    # --------------------------------------------------------
    # 9. FINAL SUMMARY
    # --------------------------------------------------------

    print("\n========== FINAL SUMMARY ==========")

    print(f"Original observations: {len(df)}")
    print(f"Zero-wait observations: {zero_count}")
    print(f"Positive-wait observations: {len(positive_df)}")

    print("\n========== GENERATED FILES ==========")

    print(f"Statistics: {statistics_path}")
    print(f"Quantile analysis: {quantile_path}")
    print(f"Correlations: {correlation_path}")
    print(f"Positive observations: {positive_path}")
    print(f"SHAP scatter plot: {shap_plot_path}")
    print(f"Quantile SHAP plot: {quantile_plot_path}")

    print("\nPositive waiting-time analysis completed!")


# ============================================================
# SCRIPT ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()

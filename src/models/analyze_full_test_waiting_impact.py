
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import xgboost as xgb
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT / "models" / "model_c_offers_maximum.json"
)

TEST_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "experimental_test_dataset.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "reports" / "evaluation"
FIGURE_DIR = PROJECT_ROOT / "reports" / "figures"

TARGET_COLUMN = "observed_remaining_time_hours"

WAITING_FEATURE = "waiting_after_offers_hours"
MAX_WAITING_FEATURE = "maximum_waiting_hours"

NUMBER_OF_GROUPS = 5


# ============================================================
# MAIN FUNCTION
# ============================================================

def main():

    print("=" * 70)
    print("FULL TEST DATASET - WAITING-TIME IMPACT ANALYSIS")
    print("=" * 70)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # 1. LOAD MODEL
    # --------------------------------------------------------

    print("\n1. Loading Model C...")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    model = xgb.XGBRegressor()
    model.load_model(MODEL_PATH)

    print("Model loaded successfully!")

    # --------------------------------------------------------
    # 2. LOAD FULL TEST DATASET
    # --------------------------------------------------------

    print("\n2. Loading full test dataset...")

    if not TEST_PATH.exists():
        raise FileNotFoundError(
            f"Test dataset not found: {TEST_PATH}"
        )

    df = pd.read_csv(TEST_PATH)

    if TARGET_COLUMN not in df.columns:
        raise ValueError(
            f"Missing target column: {TARGET_COLUMN}"
        )

    X_test = df.drop(columns=[TARGET_COLUMN])
    y_test = df[TARGET_COLUMN]

    model_features = model.get_booster().feature_names

    if model_features is None:
        raise ValueError(
            "Model feature names are unavailable."
        )

    missing_features = [
        feature
        for feature in model_features
        if feature not in X_test.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing model features: {missing_features}"
        )

    X_test = X_test[model_features].copy()

    if X_test.isnull().any().any():
        raise ValueError(
            "Missing values found in test features."
        )

    for feature in [WAITING_FEATURE, MAX_WAITING_FEATURE]:

        if feature not in X_test.columns:
            raise ValueError(
                f"Missing feature: {feature}"
            )

    print(f"Test observations: {len(X_test)}")
    print(f"Model features: {len(X_test.columns)}")

    # --------------------------------------------------------
    # 3. GENERATE PREDICTIONS
    # --------------------------------------------------------

    print("\n3. Generating predictions...")

    predictions = model.predict(X_test)

    print("Predictions generated successfully!")

    # --------------------------------------------------------
    # 4. CALCULATE SHAP VALUES
    # --------------------------------------------------------

    print("\n4. Calculating SHAP values for all test observations...")

    explainer = shap.TreeExplainer(model)

    shap_values = explainer.shap_values(X_test)

    shap_array = np.asarray(shap_values)

    if shap_array.ndim != 2:
        raise ValueError(
            f"Unexpected SHAP output shape: {shap_array.shape}"
        )

    if shap_array.shape != X_test.shape:
        raise ValueError(
            "SHAP dimensions do not match test features."
        )

    print("SHAP values calculated successfully!")
    print(f"SHAP matrix shape: {shap_array.shape}")

    # --------------------------------------------------------
    # 5. PREPARE ANALYSIS DATASET
    # --------------------------------------------------------

    print("\n5. Preparing full analysis dataset...")

    waiting_index = X_test.columns.get_loc(WAITING_FEATURE)

    maximum_index = X_test.columns.get_loc(MAX_WAITING_FEATURE)

    analysis_df = pd.DataFrame({
        "waiting_after_offers_hours": X_test[WAITING_FEATURE].values,
        "maximum_waiting_hours": X_test[MAX_WAITING_FEATURE].values,
        "actual_remaining_time_hours": y_test.values,
        "predicted_remaining_time_hours": predictions,
        "waiting_after_offers_shap": shap_array[:, waiting_index],
        "maximum_waiting_shap": shap_array[:, maximum_index],
    })

    analysis_df["waiting_after_offers_days"] = (
        analysis_df[WAITING_FEATURE] / 24
    )

    analysis_df["maximum_waiting_days"] = (
        analysis_df[MAX_WAITING_FEATURE] / 24
    )

    # --------------------------------------------------------
    # 6. FULL DATASET WAITING STATISTICS
    # --------------------------------------------------------

    print("\n6. Calculating full waiting-time statistics...")

    waiting_stats = analysis_df[
        [
            "waiting_after_offers_hours",
            "waiting_after_offers_days",
            "maximum_waiting_hours",
            "maximum_waiting_days",
        ]
    ].describe().T

    print("\n========== FULL WAITING-TIME STATISTICS ==========")

    print(waiting_stats.to_string())

    stats_path = (
        OUTPUT_DIR / "full_test_waiting_statistics.csv"
    )

    waiting_stats.to_csv(stats_path)

    # --------------------------------------------------------
    # 7. POSITIVE WAITING ANALYSIS
    # --------------------------------------------------------

    print("\n7. Analyzing positive waiting observations...")

    positive_df = analysis_df[
        analysis_df[WAITING_FEATURE] > 0
    ].copy()

    zero_count = len(analysis_df) - len(positive_df)

    print(f"Total observations: {len(analysis_df)}")
    print(f"Zero-wait observations: {zero_count}")
    print(f"Positive-wait observations: {len(positive_df)}")

    positive_stats = positive_df[
        [
            WAITING_FEATURE,
            "waiting_after_offers_days",
            SHAP_COLUMN := "waiting_after_offers_shap",
        ]
    ].describe().T

    print("\n========== POSITIVE WAITING STATISTICS ==========")

    print(positive_stats.to_string())

    positive_stats_path = (
        OUTPUT_DIR / "full_test_positive_waiting_statistics.csv"
    )

    positive_stats.to_csv(positive_stats_path)

    # --------------------------------------------------------
    # 8. QUANTILE ANALYSIS
    # --------------------------------------------------------

    print("\n8. Creating positive waiting quantile groups...")

    if len(positive_df) < NUMBER_OF_GROUPS:
        raise ValueError(
            "Not enough positive waiting observations for quantiles."
        )

    positive_df["waiting_quantile_group"] = pd.qcut(
        positive_df[WAITING_FEATURE],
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
            observations=(WAITING_FEATURE, "count"),
            minimum_waiting_hours=(WAITING_FEATURE, "min"),
            median_waiting_hours=(WAITING_FEATURE, "median"),
            maximum_waiting_hours=(WAITING_FEATURE, "max"),
            average_shap=("waiting_after_offers_shap", "mean"),
            median_shap=("waiting_after_offers_shap", "median"),
            average_absolute_shap=(
                "waiting_after_offers_shap",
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

    quantile_analysis["median_waiting_days"] = (
        quantile_analysis["median_waiting_hours"] / 24
    )

    print("\n========== FULL TEST QUANTILE ANALYSIS ==========")

    print(quantile_analysis.to_string(index=False))

    quantile_path = (
        OUTPUT_DIR / "full_test_waiting_quantile_analysis.csv"
    )

    quantile_analysis.to_csv(
        quantile_path,
        index=False
    )

    # --------------------------------------------------------
    # 9. CORRELATION ANALYSIS
    # --------------------------------------------------------

    print("\n9. Calculating Spearman correlations...")

    correlation_columns = [
        WAITING_FEATURE,
        "waiting_after_offers_shap",
        MAX_WAITING_FEATURE,
        "predicted_remaining_time_hours",
        "actual_remaining_time_hours",
    ]

    full_correlation = analysis_df[
        correlation_columns
    ].corr(method="spearman")

    positive_correlation = positive_df[
        correlation_columns
    ].corr(method="spearman")

    print("\n========== FULL DATASET CORRELATION ==========")

    print(full_correlation.to_string())

    print("\n========== POSITIVE WAITING CORRELATION ==========")

    print(positive_correlation.to_string())

    full_correlation.to_csv(
        OUTPUT_DIR / "full_test_waiting_correlations.csv"
    )

    positive_correlation.to_csv(
        OUTPUT_DIR / "full_test_positive_waiting_correlations.csv"
    )

    # --------------------------------------------------------
    # 10. WAITING TIME VS SHAP PLOT
    # --------------------------------------------------------

    print("\n10. Generating full waiting-time SHAP plot...")

    plt.figure(figsize=(11, 6))

    plt.scatter(
        positive_df["waiting_after_offers_days"],
        positive_df["waiting_after_offers_shap"],
        alpha=0.3,
        s=12
    )

    plt.axhline(
        y=0,
        linestyle="--"
    )

    plt.xlabel("Waiting After Offers (Days)")
    plt.ylabel("SHAP Contribution (Hours)")

    plt.title(
        "Full Test Dataset: Positive Waiting Time vs SHAP"
    )

    plt.tight_layout()

    shap_plot_path = (
        FIGURE_DIR / "full_test_waiting_vs_shap.png"
    )

    plt.savefig(
        shap_plot_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Saved: {shap_plot_path}")

    # --------------------------------------------------------
    # 11. QUANTILE SHAP PLOT
    # --------------------------------------------------------

    print("\n11. Generating quantile SHAP plot...")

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
        "Full Test Dataset: SHAP by Positive Waiting Quantile"
    )

    plt.xticks(
        quantile_analysis["waiting_quantile_group"]
    )

    plt.tight_layout()

    quantile_plot_path = (
        FIGURE_DIR / "full_test_waiting_quantile_shap.png"
    )

    plt.savefig(
        quantile_plot_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Saved: {quantile_plot_path}")

    # --------------------------------------------------------
    # 12. PREDICTED VS ACTUAL REMAINING TIME
    # --------------------------------------------------------

    print("\n12. Generating prediction relationship plot...")

    plt.figure(figsize=(10, 6))

    plt.scatter(
        positive_df["waiting_after_offers_days"],
        positive_df["predicted_remaining_time_hours"] / 24,
        alpha=0.3,
        s=12
    )

    plt.xlabel("Waiting After Offers (Days)")
    plt.ylabel("Predicted Remaining Time (Days)")

    plt.title(
        "Full Test Dataset: Waiting Time vs Predicted Remaining Time"
    )

    plt.tight_layout()

    prediction_plot_path = (
        FIGURE_DIR / "full_test_waiting_vs_prediction.png"
    )

    plt.savefig(
        prediction_plot_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Saved: {prediction_plot_path}")

    # --------------------------------------------------------
    # 13. SAVE FULL OBSERVATION DATASET
    # --------------------------------------------------------

    print("\n13. Saving full analysis dataset...")

    analysis_path = (
        OUTPUT_DIR / "full_test_waiting_impact_analysis.csv"
    )

    analysis_df.to_csv(
        analysis_path,
        index=False
    )

    positive_path = (
        OUTPUT_DIR / "full_test_positive_waiting_observations.csv"
    )

    positive_df.to_csv(
        positive_path,
        index=False
    )

    # --------------------------------------------------------
    # 14. FINAL SUMMARY
    # --------------------------------------------------------

    print("\n========== FINAL SUMMARY ==========")

    print(f"Total test observations: {len(analysis_df)}")
    print(f"Positive waiting observations: {len(positive_df)}")
    print(f"Zero waiting observations: {zero_count}")

    print("\n========== GENERATED FILES ==========")

    print(f"Full waiting statistics: {stats_path}")
    print(f"Positive waiting statistics: {positive_stats_path}")
    print(f"Quantile analysis: {quantile_path}")
    print(f"Full observation data: {analysis_path}")
    print(f"Positive observations: {positive_path}")
    print(f"SHAP plot: {shap_plot_path}")
    print(f"Quantile plot: {quantile_plot_path}")
    print(f"Prediction plot: {prediction_plot_path}")

    print("\nFull test waiting-time analysis completed successfully!")


# ============================================================
# SCRIPT ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()

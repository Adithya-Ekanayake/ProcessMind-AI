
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

WAITING_FEATURES = {
    "After offers": "waiting_after_offers_hours",
    "After incomplete files": "waiting_after_incomplete_files_hours",
}

SHAP_COLUMNS = {
    "After offers": "waiting_after_offers_shap",
    "After incomplete files": "waiting_after_incomplete_files_shap",
}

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
    print("WAITING ACTIVITY IMPACT COMPARISON")
    print("=" * 70)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # 1. LOAD MODEL
    # --------------------------------------------------------

    print("\n1. Loading Model C...")

    model = xgb.XGBRegressor()
    model.load_model(MODEL_PATH)

    model_features = model.get_booster().feature_names

    if model_features is None:
        raise ValueError("Model feature names are unavailable.")

    print("Model loaded successfully!")

    # --------------------------------------------------------
    # 2. LOAD TEST DATASET
    # --------------------------------------------------------

    print("\n2. Loading experimental test dataset...")

    df = pd.read_csv(TEST_PATH)

    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Missing target: {TARGET_COLUMN}")

    X_test = df.drop(columns=[TARGET_COLUMN])
    y_test = df[TARGET_COLUMN]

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
        raise ValueError("Missing values found in test data.")

    for feature in WAITING_FEATURES.values():

        if feature not in X_test.columns:
            raise ValueError(f"Missing waiting feature: {feature}")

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

    print("\n4. Calculating SHAP values for the full test dataset...")

    explainer = shap.TreeExplainer(model)

    shap_values = explainer.shap_values(X_test)

    shap_array = np.asarray(shap_values)

    if shap_array.shape != X_test.shape:
        raise ValueError(
            f"Unexpected SHAP shape: {shap_array.shape}"
        )

    print("SHAP calculation completed!")
    print(f"SHAP matrix shape: {shap_array.shape}")

    # --------------------------------------------------------
    # 5. BUILD COMPARISON DATASET
    # --------------------------------------------------------

    print("\n5. Preparing waiting activity comparison...")

    analysis_df = pd.DataFrame({
        "actual_remaining_time_hours": y_test.values,
        "predicted_remaining_time_hours": predictions,
    })

    for activity_name, feature_name in WAITING_FEATURES.items():

        feature_index = X_test.columns.get_loc(feature_name)

        shap_column = SHAP_COLUMNS[activity_name]

        analysis_df[feature_name] = (
            X_test[feature_name].values
        )

        analysis_df[shap_column] = (
            shap_array[:, feature_index]
        )

        analysis_df[feature_name.replace("_hours", "_days")] = (
            X_test[feature_name].values / 24
        )

    # --------------------------------------------------------
    # 6. GLOBAL FEATURE IMPORTANCE
    # --------------------------------------------------------

    print("\n6. Comparing global SHAP importance...")

    importance_results = []

    for activity_name, feature_name in WAITING_FEATURES.items():

        shap_column = SHAP_COLUMNS[activity_name]

        values = analysis_df[shap_column]

        importance_results.append({
            "activity": activity_name,
            "feature": feature_name,
            "mean_absolute_shap": values.abs().mean(),
            "mean_shap": values.mean(),
            "median_shap": values.median(),
            "minimum_shap": values.min(),
            "maximum_shap": values.max(),
            "positive_shap_percentage": (
                (values > 0).mean() * 100
            ),
            "negative_shap_percentage": (
                (values < 0).mean() * 100
            ),
        })

    importance_df = pd.DataFrame(importance_results)

    print("\n========== GLOBAL SHAP IMPORTANCE ==========")

    print(importance_df.to_string(index=False))

    importance_path = (
        OUTPUT_DIR / "waiting_activity_shap_comparison.csv"
    )

    importance_df.to_csv(
        importance_path,
        index=False
    )

    # --------------------------------------------------------
    # 7. POSITIVE WAITING OBSERVATION ANALYSIS
    # --------------------------------------------------------

    print("\n7. Comparing positive waiting observations...")

    positive_results = []

    for activity_name, feature_name in WAITING_FEATURES.items():

        shap_column = SHAP_COLUMNS[activity_name]

        subset = analysis_df[
            analysis_df[feature_name] > 0
        ]

        result = {
            "activity": activity_name,
            "positive_waiting_observations": len(subset),
            "percentage_of_test_data": (
                len(subset) / len(analysis_df) * 100
            ),
            "average_waiting_hours": subset[feature_name].mean(),
            "median_waiting_hours": subset[feature_name].median(),
            "average_shap": subset[shap_column].mean(),
            "median_shap": subset[shap_column].median(),
            "average_absolute_shap": subset[shap_column].abs().mean(),
            "spearman_waiting_vs_shap": (
                subset[feature_name].corr(
                    subset[shap_column],
                    method="spearman"
                )
            ),
            "spearman_waiting_vs_prediction": (
                subset[feature_name].corr(
                    subset["predicted_remaining_time_hours"],
                    method="spearman"
                )
            ),
            "spearman_waiting_vs_actual": (
                subset[feature_name].corr(
                    subset["actual_remaining_time_hours"],
                    method="spearman"
                )
            ),
        }

        positive_results.append(result)

    positive_df = pd.DataFrame(positive_results)

    print("\n========== POSITIVE WAITING COMPARISON ==========")

    print(positive_df.to_string(index=False))

    positive_path = (
        OUTPUT_DIR / "waiting_activity_positive_comparison.csv"
    )

    positive_df.to_csv(
        positive_path,
        index=False
    )

    # --------------------------------------------------------
    # 8. THRESHOLD COMPARISON
    # --------------------------------------------------------

    print("\n8. Comparing practical waiting thresholds...")

    threshold_results = []

    for activity_name, feature_name in WAITING_FEATURES.items():

        shap_column = SHAP_COLUMNS[activity_name]

        for threshold_name, threshold_hours in THRESHOLDS.items():

            subset = analysis_df[
                analysis_df[feature_name] >= threshold_hours
            ]

            if subset.empty:
                continue

            threshold_results.append({
                "activity": activity_name,
                "threshold": threshold_name,
                "minimum_waiting_hours": threshold_hours,
                "observations": len(subset),
                "percentage_of_test_data": (
                    len(subset) / len(analysis_df) * 100
                ),
                "average_waiting_hours": (
                    subset[feature_name].mean()
                ),
                "average_shap": (
                    subset[shap_column].mean()
                ),
                "average_absolute_shap": (
                    subset[shap_column].abs().mean()
                ),
                "average_predicted_remaining_hours": (
                    subset["predicted_remaining_time_hours"].mean()
                ),
                "average_actual_remaining_hours": (
                    subset["actual_remaining_time_hours"].mean()
                ),
                "spearman_waiting_vs_shap": (
                    subset[feature_name].corr(
                        subset[shap_column],
                        method="spearman"
                    )
                ),
            })

    threshold_df = pd.DataFrame(threshold_results)

    print("\n========== WAITING THRESHOLD COMPARISON ==========")

    print(threshold_df.to_string(index=False))

    threshold_path = (
        OUTPUT_DIR / "waiting_activity_threshold_comparison.csv"
    )

    threshold_df.to_csv(
        threshold_path,
        index=False
    )

    # --------------------------------------------------------
    # 9. MUTUALLY EXCLUSIVE WAITING DURATION GROUPS
    # --------------------------------------------------------

    print("\n9. Comparing waiting duration groups...")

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

    duration_results = []

    for activity_name, feature_name in WAITING_FEATURES.items():

        shap_column = SHAP_COLUMNS[activity_name]

        activity_df = analysis_df.copy()

        activity_df["waiting_duration_group"] = pd.cut(
            activity_df[feature_name],
            bins=bins,
            labels=labels,
            right=False,
            include_lowest=True
        )

        grouped = (
            activity_df
            .groupby(
                "waiting_duration_group",
                observed=False
            )
            .agg(
                observations=(feature_name, "count"),
                average_waiting_hours=(feature_name, "mean"),
                median_waiting_hours=(feature_name, "median"),
                average_shap=(shap_column, "mean"),
                median_shap=(shap_column, "median"),
                average_absolute_shap=(
                    shap_column,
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

        grouped["activity"] = activity_name

        duration_results.append(grouped)

    duration_df = pd.concat(
        duration_results,
        ignore_index=True
    )

    print("\n========== DURATION GROUP COMPARISON ==========")

    print(duration_df.to_string(index=False))

    duration_path = (
        OUTPUT_DIR / "waiting_activity_duration_comparison.csv"
    )

    duration_df.to_csv(
        duration_path,
        index=False
    )

    # --------------------------------------------------------
    # 10. CORRELATION BETWEEN WAITING FEATURES
    # --------------------------------------------------------

    print("\n10. Comparing waiting feature relationships...")

    waiting_columns = list(WAITING_FEATURES.values())

    waiting_correlation = analysis_df[
        waiting_columns
    ].corr(method="spearman")

    print("\n========== WAITING FEATURE CORRELATION ==========")

    print(waiting_correlation.to_string())

    waiting_correlation.to_csv(
        OUTPUT_DIR / "waiting_activity_feature_correlation.csv"
    )

    # --------------------------------------------------------
    # 11. GLOBAL SHAP IMPORTANCE PLOT
    # --------------------------------------------------------

    print("\n11. Generating global SHAP comparison plot...")

    plt.figure(figsize=(9, 6))

    plt.bar(
        importance_df["activity"],
        importance_df["mean_absolute_shap"]
    )

    plt.ylabel("Mean Absolute SHAP Contribution (Hours)")
    plt.xlabel("Waiting Activity")

    plt.title(
        "Waiting Activity Comparison - Global SHAP Importance"
    )

    plt.xticks(rotation=15)

    plt.tight_layout()

    importance_plot_path = (
        FIGURE_DIR / "waiting_activity_shap_importance.png"
    )

    plt.savefig(
        importance_plot_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Saved: {importance_plot_path}")

    # --------------------------------------------------------
    # 12. WAITING VS SHAP SCATTER PLOTS
    # --------------------------------------------------------

    print("\n12. Generating waiting vs SHAP plots...")

    for activity_name, feature_name in WAITING_FEATURES.items():

        shap_column = SHAP_COLUMNS[activity_name]

        subset = analysis_df[
            analysis_df[feature_name] > 0
        ]

        plt.figure(figsize=(10, 6))

        plt.scatter(
            subset[feature_name] / 24,
            subset[shap_column],
            alpha=0.25,
            s=10
        )

        plt.axhline(
            y=0,
            linestyle="--"
        )

        plt.xlabel("Waiting Duration (Days)")
        plt.ylabel("SHAP Contribution (Hours)")

        plt.title(
            f"Positive Waiting vs SHAP - {activity_name}"
        )

        plt.tight_layout()

        safe_name = (
            activity_name.lower().replace(" ", "_")
        )

        plot_path = (
            FIGURE_DIR
            / f"waiting_shap_{safe_name}.png"
        )

        plt.savefig(
            plot_path,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

        print(f"Saved: {plot_path}")

    # --------------------------------------------------------
    # 13. SAVE FULL ANALYSIS DATASET
    # --------------------------------------------------------

    print("\n13. Saving complete comparison dataset...")

    analysis_path = (
        OUTPUT_DIR / "waiting_activity_full_test_analysis.csv"
    )

    analysis_df.to_csv(
        analysis_path,
        index=False
    )

    # --------------------------------------------------------
    # 14. FINAL SUMMARY
    # --------------------------------------------------------

    print("\n========== FINAL SUMMARY ==========")

    print(f"Total test observations: {len(analysis_df)}")

    for activity_name, feature_name in WAITING_FEATURES.items():

        count = (analysis_df[feature_name] > 0).sum()

        print(
            f"{activity_name}: {count} positive waiting observations"
        )

    print("\n========== GENERATED FILES ==========")

    print(f"Global SHAP comparison: {importance_path}")
    print(f"Positive waiting comparison: {positive_path}")
    print(f"Threshold comparison: {threshold_path}")
    print(f"Duration comparison: {duration_path}")
    print(f"Waiting feature correlation: {OUTPUT_DIR / 'waiting_activity_feature_correlation.csv'}")
    print(f"Full analysis: {analysis_path}")
    print(f"Global SHAP plot: {importance_plot_path}")

    print(
        "\nWaiting activity impact comparison completed successfully!"
    )


# ============================================================
# SCRIPT ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()

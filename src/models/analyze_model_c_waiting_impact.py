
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

SAMPLE_SIZE = 3000
RANDOM_STATE = 42


# ============================================================
# MAIN FUNCTION
# ============================================================

def main():

    print("=" * 70)
    print("MODEL C - WAITING-TIME IMPACT ANALYSIS")
    print("=" * 70)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # 1. LOAD MODEL
    # --------------------------------------------------------

    print("\n1. Loading Model C...")

    model = xgb.XGBRegressor()
    model.load_model(MODEL_PATH)

    print("Model loaded successfully!")

    # --------------------------------------------------------
    # 2. LOAD TEST DATASET
    # --------------------------------------------------------

    print("\n2. Loading test dataset...")

    df = pd.read_csv(TEST_PATH)

    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Missing target column: {TARGET_COLUMN}")

    X_test = df.drop(columns=[TARGET_COLUMN])
    y_test = df[TARGET_COLUMN]

    model_features = model.get_booster().feature_names

    if model_features is None:
        raise ValueError("Model feature names are unavailable.")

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
        raise ValueError("Missing values found in test features.")

    for feature in [WAITING_FEATURE, MAX_WAITING_FEATURE]:
        if feature not in X_test.columns:
            raise ValueError(f"Missing feature: {feature}")

    print(f"Test observations: {len(X_test)}")
    print(f"Model features: {len(X_test.columns)}")

    # --------------------------------------------------------
    # 3. SELECT SAMPLE
    # --------------------------------------------------------

    print("\n3. Selecting analysis sample...")

    sample_size = min(SAMPLE_SIZE, len(X_test))

    X_sample = X_test.sample(
        n=sample_size,
        random_state=RANDOM_STATE
    )

    y_sample = y_test.loc[X_sample.index]

    print(f"Sample size: {len(X_sample)}")

    # --------------------------------------------------------
    # 4. CALCULATE SHAP VALUES
    # --------------------------------------------------------

    print("\n4. Calculating SHAP values...")

    explainer = shap.TreeExplainer(model)

    shap_values = explainer.shap_values(X_sample)

    shap_array = np.asarray(shap_values)

    if shap_array.ndim != 2:
        raise ValueError(
            f"Unexpected SHAP output shape: {shap_array.shape}"
        )

    print("SHAP values calculated successfully!")

    # --------------------------------------------------------
    # 5. CREATE ANALYSIS DATASET
    # --------------------------------------------------------

    print("\n5. Preparing waiting-time analysis...")

    waiting_index = X_sample.columns.get_loc(WAITING_FEATURE)

    maximum_index = X_sample.columns.get_loc(MAX_WAITING_FEATURE)

    predictions = model.predict(X_sample)

    analysis_df = pd.DataFrame({
        "waiting_after_offers_hours": X_sample[WAITING_FEATURE].values,
        "maximum_waiting_hours": X_sample[MAX_WAITING_FEATURE].values,
        "actual_remaining_time_hours": y_sample.values,
        "predicted_remaining_time_hours": predictions,
        "waiting_after_offers_shap": shap_array[:, waiting_index],
        "maximum_waiting_shap": shap_array[:, maximum_index],
    })

    analysis_df["waiting_after_offers_days"] = (
        analysis_df["waiting_after_offers_hours"] / 24
    )

    analysis_df["maximum_waiting_days"] = (
        analysis_df["maximum_waiting_hours"] / 24
    )

    # --------------------------------------------------------
    # 6. WAITING-TIME DESCRIPTIVE STATISTICS
    # --------------------------------------------------------

    print("\n6. Waiting-time descriptive statistics...")

    waiting_stats = analysis_df[
        [
            "waiting_after_offers_hours",
            "waiting_after_offers_days",
            "maximum_waiting_hours",
            "maximum_waiting_days",
        ]
    ].describe().T

    print("\n========== WAITING-TIME STATISTICS ==========")

    print(waiting_stats.to_string())

    waiting_stats_path = (
        OUTPUT_DIR / "model_c_waiting_time_statistics.csv"
    )

    waiting_stats.to_csv(waiting_stats_path)

    # --------------------------------------------------------
    # 7. WAITING-TIME SHAP RELATIONSHIP
    # --------------------------------------------------------

    print("\n7. Analyzing waiting-time SHAP relationship...")

    shap_relationship = analysis_df[
        [
            "waiting_after_offers_hours",
            "waiting_after_offers_days",
            "waiting_after_offers_shap",
            "maximum_waiting_hours",
            "maximum_waiting_days",
            "maximum_waiting_shap",
        ]
    ].copy()

    print("\nCorrelation between waiting time and SHAP value:")

    print(
        shap_relationship[
            [
                "waiting_after_offers_hours",
                "waiting_after_offers_shap",
                "maximum_waiting_hours",
                "maximum_waiting_shap",
            ]
        ].corr().to_string()
    )

    # --------------------------------------------------------
    # 8. WAITING-TIME GROUP ANALYSIS
    # --------------------------------------------------------

    print("\n8. Grouping observations by waiting duration...")

    bins = [-0.001, 1, 24, 72, 168, 336, np.inf]

    labels = [
        "0-1 hours",
        "1-24 hours",
        "1-3 days",
        "3-7 days",
        "7-14 days",
        "14+ days",
    ]

    analysis_df["waiting_group"] = pd.cut(
        analysis_df["waiting_after_offers_hours"],
        bins=bins,
        labels=labels,
        include_lowest=True
    )

    group_analysis = (
        analysis_df
        .groupby("waiting_group", observed=False)
        .agg(
            observations=("waiting_after_offers_hours", "count"),
            average_waiting_hours=(
                "waiting_after_offers_hours", "mean"
            ),
            average_shap=(
                "waiting_after_offers_shap", "mean"
            ),
            average_absolute_shap=(
                "waiting_after_offers_shap",
                lambda values: np.abs(values).mean()
            ),
            average_predicted_remaining_hours=(
                "predicted_remaining_time_hours", "mean"
            ),
            average_actual_remaining_hours=(
                "actual_remaining_time_hours", "mean"
            ),
        )
        .reset_index()
    )

    print("\n========== WAITING DURATION GROUP ANALYSIS ==========")

    print(group_analysis.to_string(index=False))

    group_path = (
        OUTPUT_DIR / "model_c_waiting_duration_groups.csv"
    )

    group_analysis.to_csv(group_path, index=False)

    # --------------------------------------------------------
    # 9. SAVE OBSERVATION-LEVEL ANALYSIS
    # --------------------------------------------------------

    print("\n9. Saving observation-level results...")

    analysis_path = (
        OUTPUT_DIR / "model_c_waiting_impact_analysis.csv"
    )

    analysis_df.to_csv(analysis_path, index=False)

    # --------------------------------------------------------
    # 10. SHAP DEPENDENCE PLOT - OFFERS WAITING
    # --------------------------------------------------------

    print("\n10. Generating offers waiting dependence plot...")

    shap.dependence_plot(
        WAITING_FEATURE,
        shap_values,
        X_sample,
        interaction_index=None,
        show=False
    )

    plt.tight_layout()

    offers_plot_path = (
        FIGURE_DIR / "model_c_waiting_after_offers_dependence.png"
    )

    plt.savefig(
        offers_plot_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Saved: {offers_plot_path}")

    # --------------------------------------------------------
    # 11. SHAP DEPENDENCE PLOT - MAXIMUM WAITING
    # --------------------------------------------------------

    print("\n11. Generating maximum waiting dependence plot...")

    shap.dependence_plot(
        MAX_WAITING_FEATURE,
        shap_values,
        X_sample,
        interaction_index=None,
        show=False
    )

    plt.tight_layout()

    maximum_plot_path = (
        FIGURE_DIR / "model_c_maximum_waiting_dependence.png"
    )

    plt.savefig(
        maximum_plot_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Saved: {maximum_plot_path}")

    # --------------------------------------------------------
    # 12. GENERATE PREDICTION RELATIONSHIP PLOT
    # --------------------------------------------------------

    print("\n12. Generating prediction relationship plot...")

    plt.figure(figsize=(10, 6))

    plt.scatter(
        analysis_df["waiting_after_offers_days"],
        analysis_df["predicted_remaining_time_hours"] / 24,
        alpha=0.35,
        s=18
    )

    plt.xlabel("Waiting After Offers (Days)")
    plt.ylabel("Predicted Remaining Time (Days)")
    plt.title(
        "Model C: Waiting After Offers vs Predicted Remaining Time"
    )

    plt.tight_layout()

    prediction_plot_path = (
        FIGURE_DIR / "model_c_waiting_vs_prediction.png"
    )

    plt.savefig(
        prediction_plot_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Saved: {prediction_plot_path}")

    # --------------------------------------------------------
    # 13. FINAL SUMMARY
    # --------------------------------------------------------

    print("\n========== GENERATED FILES ==========")

    print(f"Waiting statistics: {waiting_stats_path}")
    print(f"Waiting groups: {group_path}")
    print(f"Observation analysis: {analysis_path}")
    print(f"Offers SHAP plot: {offers_plot_path}")
    print(f"Maximum waiting SHAP plot: {maximum_plot_path}")
    print(f"Prediction plot: {prediction_plot_path}")

    print("\nModel C waiting-time impact analysis completed!")


# ============================================================
# SCRIPT ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()

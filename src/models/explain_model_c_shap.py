
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import xgboost as xgb
import matplotlib.pyplot as plt


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "model_c_offers_maximum.json"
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

WAITING_FEATURES = [
    "waiting_after_offers_hours",
    "maximum_waiting_hours",
]

SAMPLE_SIZE = 1000
RANDOM_STATE = 42


# ============================================================
# MAIN FUNCTION
# ============================================================

def main():

    print("=" * 65)
    print("MODEL C - SHAP EXPLAINABILITY ANALYSIS")
    print("=" * 65)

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

    print("Model C loaded successfully!")

    # --------------------------------------------------------
    # 2. LOAD TEST DATASET
    # --------------------------------------------------------

    print("\n2. Loading test dataset...")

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

    print(f"Original test features: {len(X_test.columns)}")
    print(f"Test observations: {len(X_test)}")

    # --------------------------------------------------------
    # 3. MATCH MODEL FEATURES
    # --------------------------------------------------------

    print("\n3. Matching Model C features...")

    model_features = model.get_booster().feature_names

    if model_features is None:
        raise ValueError(
            "Model does not contain feature names."
        )

    missing_features = [
        feature
        for feature in model_features
        if feature not in X_test.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing features required by Model C: {missing_features}"
        )

    # Select only the features used during Model C training.
    # Preserve the exact training feature order.

    X_test = X_test[model_features].copy()

    print(f"Features selected for Model C: {len(X_test.columns)}")
    print("Feature matching successful!")

    if X_test.isnull().any().any():
        raise ValueError(
            "Test dataset contains missing values."
        )

    for feature in WAITING_FEATURES:

        if feature not in X_test.columns:
            raise ValueError(
                f"Missing waiting feature: {feature}"
            )

    print("Waiting-time features verified!")

    # --------------------------------------------------------
    # 4. SELECT REPRODUCIBLE SAMPLE
    # --------------------------------------------------------

    print("\n4. Selecting SHAP sample...")

    sample_size = min(
        SAMPLE_SIZE,
        len(X_test)
    )

    X_sample = X_test.sample(
        n=sample_size,
        random_state=RANDOM_STATE
    )

    print(f"Sample size: {len(X_sample)}")

    # --------------------------------------------------------
    # 5. CALCULATE SHAP VALUES
    # --------------------------------------------------------

    print("\n5. Calculating SHAP values...")

    explainer = shap.TreeExplainer(model)

    shap_values = explainer.shap_values(X_sample)

    shap_array = np.asarray(shap_values)

    if shap_array.ndim != 2:
        raise ValueError(
            f"Unexpected SHAP output shape: {shap_array.shape}"
        )

    if shap_array.shape[1] != len(X_sample.columns):
        raise ValueError(
            "SHAP feature count does not match test feature count."
        )

    print("SHAP values calculated successfully!")

    print(f"SHAP matrix shape: {shap_array.shape}")

    # --------------------------------------------------------
    # 6. CALCULATE SHAP FEATURE IMPORTANCE
    # --------------------------------------------------------

    print("\n6. Calculating SHAP feature importance...")

    importance = pd.DataFrame({
        "feature": X_sample.columns,
        "mean_absolute_shap": np.abs(shap_array).mean(axis=0),
        "mean_shap": shap_array.mean(axis=0),
    })

    importance = importance.sort_values(
        by="mean_absolute_shap",
        ascending=False
    ).reset_index(drop=True)

    importance.insert(
        0,
        "rank",
        range(1, len(importance) + 1)
    )

    importance_path = (
        OUTPUT_DIR
        / "model_c_shap_feature_importance.csv"
    )

    importance.to_csv(
        importance_path,
        index=False
    )

    print("\n========== TOP 20 FEATURES ==========")

    print(
        importance.head(20).to_string(index=False)
    )

    # --------------------------------------------------------
    # 7. ANALYZE WAITING-TIME FEATURES
    # --------------------------------------------------------

    print("\n7. Analyzing waiting-time features...")

    waiting_importance = importance[
        importance["feature"].isin(WAITING_FEATURES)
    ].copy()

    waiting_importance = waiting_importance.sort_values(
        by="mean_absolute_shap",
        ascending=False
    )

    print("\n========== WAITING FEATURE IMPORTANCE ==========")

    print(
        waiting_importance.to_string(index=False)
    )

    waiting_importance_path = (
        OUTPUT_DIR
        / "model_c_waiting_feature_shap.csv"
    )

    waiting_importance.to_csv(
        waiting_importance_path,
        index=False
    )

    # --------------------------------------------------------
    # 8. GENERATE SHAP SUMMARY PLOT
    # --------------------------------------------------------

    print("\n8. Generating SHAP summary plot...")

    shap.summary_plot(
        shap_values,
        X_sample,
        show=False,
        max_display=20
    )

    plt.tight_layout()

    summary_path = (
        FIGURE_DIR
        / "model_c_shap_summary.png"
    )

    plt.savefig(
        summary_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Saved: {summary_path}")

    # --------------------------------------------------------
    # 9. GENERATE SHAP BAR PLOT
    # --------------------------------------------------------

    print("\n9. Generating SHAP bar plot...")

    shap.summary_plot(
        shap_values,
        X_sample,
        plot_type="bar",
        show=False,
        max_display=20
    )

    plt.tight_layout()

    bar_path = (
        FIGURE_DIR
        / "model_c_shap_bar.png"
    )

    plt.savefig(
        bar_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Saved: {bar_path}")

    # --------------------------------------------------------
    # 10. SAVE SHAP ANALYSIS RESULTS
    # --------------------------------------------------------

    print("\n10. Saving analysis results...")

    print("\n========== GENERATED FILES ==========")

    print(f"Feature importance: {importance_path}")

    print(
        f"Waiting feature importance: {waiting_importance_path}"
    )

    print(f"SHAP summary plot: {summary_path}")

    print(f"SHAP bar plot: {bar_path}")

    print("\nModel C SHAP analysis completed successfully!")


# ============================================================
# SCRIPT ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()

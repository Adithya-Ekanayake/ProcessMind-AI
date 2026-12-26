
from pathlib import Path
import pandas as pd
import numpy as np
import shap
import xgboost as xgb
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT / "models"
    / "experimental_xgboost_remaining_time.json"
)

TEST_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "experimental_test_dataset.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "reports" / "evaluation"
FIGURE_DIR = PROJECT_ROOT / "reports" / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("EXPERIMENTAL XGBOOST SHAP EXPLAINABILITY")
print("=" * 60)

# --------------------------------------------------
# 1. LOAD MODEL AND TEST DATA
# --------------------------------------------------

print("\nLoading experimental XGBoost model...")

model = xgb.XGBRegressor()
model.load_model(MODEL_PATH)

print("Model loaded successfully!")

print("\nLoading test dataset...")

test_df = pd.read_csv(TEST_PATH)

target_column = "observed_remaining_time_hours"

X_test = test_df.drop(columns=[target_column])

print("Test dataset shape:", X_test.shape)

# --------------------------------------------------
# 2. SAMPLE TEST DATA
# --------------------------------------------------

print("\nSelecting sample for SHAP analysis...")

sample_size = min(1000, len(X_test))

X_sample = X_test.sample(
    n=sample_size,
    random_state=42
)

print("Sample size:", len(X_sample))

# --------------------------------------------------
# 3. GENERATE SHAP VALUES
# --------------------------------------------------

print("\nInitializing SHAP TreeExplainer...")

explainer = shap.TreeExplainer(model)

print("Calculating SHAP values...")

shap_values = explainer.shap_values(X_sample)

print("SHAP calculation completed!")

# --------------------------------------------------
# 4. CALCULATE FEATURE IMPORTANCE
# --------------------------------------------------

print("\nCalculating mean absolute SHAP importance...")

mean_shap = np.abs(shap_values).mean(axis=0)

importance_df = pd.DataFrame({
    "feature": X_sample.columns,
    "mean_absolute_shap": mean_shap
})

importance_df = importance_df.sort_values(
    by="mean_absolute_shap",
    ascending=False
)

print("\n========== TOP 20 SHAP FEATURES ==========")

print(
    importance_df.head(20).to_string(index=False)
)

importance_df.to_csv(
    OUTPUT_DIR / "experimental_xgboost_shap_importance.csv",
    index=False
)

# --------------------------------------------------
# 5. SHAP SUMMARY PLOT
# --------------------------------------------------

print("\nGenerating SHAP summary plot...")

plt.figure()

shap.summary_plot(
    shap_values,
    X_sample,
    show=False,
    max_display=20
)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "experimental_xgboost_shap_summary.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# --------------------------------------------------
# 6. SHAP BAR PLOT
# --------------------------------------------------

print("Generating SHAP bar plot...")

plt.figure()

shap.summary_plot(
    shap_values,
    X_sample,
    plot_type="bar",
    show=False,
    max_display=20
)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "experimental_xgboost_shap_bar.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# --------------------------------------------------
# 7. WAITING FEATURE ANALYSIS
# --------------------------------------------------

print("\n========== WAITING FEATURE IMPORTANCE ==========")

waiting_features = [
    "maximum_waiting_hours",
    "average_waiting_hours",
    "waiting_periods_over_7_days",
    "waiting_periods_over_14_days",
    "waiting_after_incomplete_files_hours",
    "waiting_after_offers_hours"
]

waiting_importance = importance_df[
    importance_df["feature"].isin(waiting_features)
].copy()

if not waiting_importance.empty:
    print(
        waiting_importance.to_string(index=False)
    )

    print(
        "\nCombined waiting feature SHAP importance:",
        round(
            waiting_importance["mean_absolute_shap"].sum(),
            4
        )
    )
else:
    print("No waiting-time features found!")

# --------------------------------------------------
# 8. SAVE WAITING FEATURE RESULTS
# --------------------------------------------------

waiting_importance.to_csv(
    OUTPUT_DIR / "experimental_waiting_feature_shap.csv",
    index=False
)

print("\n========== GENERATED FILES ==========")

print(
    OUTPUT_DIR / "experimental_xgboost_shap_importance.csv"
)

print(
    OUTPUT_DIR / "experimental_waiting_feature_shap.csv"
)

print(
    FIGURE_DIR / "experimental_xgboost_shap_summary.png"
)

print(
    FIGURE_DIR / "experimental_xgboost_shap_bar.png"
)

print("\nExperimental SHAP analysis completed!")

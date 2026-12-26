
from pathlib import Path

import joblib
import shap
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "processed"
MODEL_PATH = PROJECT_ROOT / "models"
REPORT_PATH = PROJECT_ROOT / "reports" / "evaluation"
FIGURE_PATH = PROJECT_ROOT / "reports" / "figures"

TARGET = "observed_remaining_time_hours"

print("Loading XGBoost model and test dataset...")

test_df = pd.read_csv(DATA_PATH / "test_dataset.csv")

X_test = test_df.drop(columns=[TARGET])

model = joblib.load(MODEL_PATH / "xgboost_remaining_time.pkl") if (
    MODEL_PATH / "xgboost_remaining_time.pkl"
).exists() else None

# Load native XGBoost model
if model is None:
    from xgboost import XGBRegressor

    model = XGBRegressor()
    model.load_model(MODEL_PATH / "xgboost_remaining_time.json")

print("Test dataset shape:", X_test.shape)

# Use a reproducible sample for SHAP analysis
sample_size = min(1000, len(X_test))
X_sample = X_test.sample(n=sample_size, random_state=42)

print("SHAP sample size:", len(X_sample))

print("\nCreating SHAP TreeExplainer...")

explainer = shap.TreeExplainer(model)

print("Calculating SHAP values...")

shap_values = explainer(X_sample)

print("\nSHAP analysis completed!")

# Global feature importance
importance_df = pd.DataFrame({
    "feature": X_sample.columns,
    "mean_absolute_shap": abs(shap_values.values).mean(axis=0)
}).sort_values(
    by="mean_absolute_shap",
    ascending=False
)

print("\n========== SHAP FEATURE IMPORTANCE ==========")
print(importance_df.head(15).to_string(index=False))

REPORT_PATH.mkdir(parents=True, exist_ok=True)
FIGURE_PATH.mkdir(parents=True, exist_ok=True)

importance_df.to_csv(
    REPORT_PATH / "xgboost_shap_importance.csv",
    index=False
)

# SHAP summary plot
plt.figure()
shap.summary_plot(
    shap_values,
    X_sample,
    show=False
)

plt.tight_layout()
plt.savefig(
    FIGURE_PATH / "xgboost_shap_summary.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# SHAP bar plot
plt.figure()
shap.plots.bar(
    shap_values,
    max_display=15,
    show=False
)

plt.tight_layout()
plt.savefig(
    FIGURE_PATH / "xgboost_shap_bar.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

print("\nSaved SHAP outputs:")
print("1. reports/evaluation/xgboost_shap_importance.csv")
print("2. reports/figures/xgboost_shap_summary.png")
print("3. reports/figures/xgboost_shap_bar.png")

print("\nXGBoost explainability analysis completed!")

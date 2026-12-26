
from pathlib import Path

import shap
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from xgboost import XGBRegressor

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "processed"
MODEL_PATH = PROJECT_ROOT / "models"
FIGURE_PATH = PROJECT_ROOT / "reports" / "figures"
REPORT_PATH = PROJECT_ROOT / "reports" / "evaluation"

TARGET = "observed_remaining_time_hours"

print("Loading model and test dataset...")

test_df = pd.read_csv(DATA_PATH / "test_dataset.csv")

X_test = test_df.drop(columns=[TARGET])
y_test = test_df[TARGET]

model = XGBRegressor()
model.load_model(MODEL_PATH / "xgboost_remaining_time.json")

# Select one test case for explanation
case_index = 0

X_case = X_test.iloc[[case_index]]
actual_time = y_test.iloc[case_index]

print("\n========== INDIVIDUAL CASE EXPLANATION ==========")

print("Selected test row:", case_index)

# Generate prediction
predicted_time = model.predict(X_case)[0]

print(f"\nActual remaining time: {actual_time:.2f} hours")
print(f"Predicted remaining time: {predicted_time:.2f} hours")

print(f"Actual remaining time: {actual_time / 24:.2f} days")
print(f"Predicted remaining time: {predicted_time / 24:.2f} days")

print(f"Prediction error: {abs(actual_time - predicted_time):.2f} hours")

# Calculate SHAP values
print("\nCalculating individual SHAP values...")

explainer = shap.TreeExplainer(model)
shap_values = explainer(X_case)

# Display strongest contributing features
contributions = pd.DataFrame({
    "feature": X_case.columns,
    "feature_value": X_case.iloc[0].values,
    "shap_value": shap_values.values[0]
})

contributions["absolute_shap"] = contributions["shap_value"].abs()

contributions = contributions.sort_values(
    by="absolute_shap",
    ascending=False
)

print("\nTop 10 prediction contributions:")
print(
    contributions[
        ["feature", "feature_value", "shap_value"]
    ].head(10).to_string(index=False)
)

# Save contribution report
REPORT_PATH.mkdir(parents=True, exist_ok=True)
FIGURE_PATH.mkdir(parents=True, exist_ok=True)

contributions.to_csv(
    REPORT_PATH / "individual_prediction_explanation.csv",
    index=False
)

# Generate waterfall plot
print("\nGenerating SHAP waterfall plot...")

shap.plots.waterfall(
    shap_values[0],
    max_display=15,
    show=False
)

plt.tight_layout()

plt.savefig(
    FIGURE_PATH / "individual_prediction_waterfall.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nIndividual prediction explanation completed!")

print("Saved:")
print("1. reports/evaluation/individual_prediction_explanation.csv")
print("2. reports/figures/individual_prediction_waterfall.png")

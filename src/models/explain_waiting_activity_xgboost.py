
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import xgboost as xgb
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
EVALUATION_DIR = PROJECT_ROOT / "reports" / "evaluation"
FIGURE_DIR = PROJECT_ROOT / "reports" / "figures"

MODEL_PATH = MODEL_DIR / "waiting_activity_xgboost.json"
TEST_PATH = DATA_DIR / "experimental_test_dataset.csv"

SHAP_OUTPUT = EVALUATION_DIR / "waiting_activity_shap_values.csv"
COMPARISON_OUTPUT = EVALUATION_DIR / "waiting_activity_shap_comparison.csv"

FEATURES = [
    "waiting_after_offers_hours",
    "waiting_after_incomplete_files_hours",
]

print("=" * 65)
print("MODEL D - WAITING ACTIVITY SHAP ANALYSIS")
print("=" * 65)

# 1. Load model and test data
print("\n1. Loading model and test data...")

model = xgb.XGBRegressor()
model.load_model(MODEL_PATH)

test_df = pd.read_csv(TEST_PATH)

X_test = test_df.drop(
    columns=["observed_remaining_time_hours"]
)

print("Test observations:", len(X_test))
print("Predictors:", len(X_test.columns))

# Verify required features
for feature in FEATURES:
    if feature not in X_test.columns:
        raise ValueError(f"Missing feature: {feature}")

# 2. Initialize SHAP
print("\n2. Initializing SHAP TreeExplainer...")

explainer = shap.TreeExplainer(model)

# 3. Calculate SHAP values
print("\n3. Calculating SHAP values for all test observations...")

shap_values = explainer.shap_values(X_test)

shap_df = pd.DataFrame(
    shap_values,
    columns=X_test.columns
)

shap_df.insert(
    0,
    "test_row_index",
    range(len(shap_df))
)

shap_df.to_csv(SHAP_OUTPUT, index=False)

print("SHAP calculation completed!")
print("SHAP shape:", shap_values.shape)

# 4. Compare waiting activity features
print("\n4. Comparing waiting activity SHAP values...")

comparison_rows = []

for feature in FEATURES:

    values = shap_df[feature]

    comparison_rows.append({
        "feature": feature,
        "mean_absolute_shap": values.abs().mean(),
        "mean_shap": values.mean(),
        "median_shap": values.median(),
        "minimum_shap": values.min(),
        "maximum_shap": values.max(),
        "positive_shap_count": (values > 0).sum(),
        "negative_shap_count": (values < 0).sum(),
        "zero_shap_count": (values == 0).sum(),
    })

comparison_df = pd.DataFrame(comparison_rows)

comparison_df = comparison_df.sort_values(
    "mean_absolute_shap",
    ascending=False
)

comparison_df.to_csv(
    COMPARISON_OUTPUT,
    index=False
)

print("\n========== WAITING ACTIVITY COMPARISON ==========")
print(comparison_df.to_string(index=False))

# 5. Analyze actual waiting-time values
print("\n5. Analyzing waiting-time distributions...")

for feature in FEATURES:

    print(f"\n{feature}")

    print(
        X_test[feature].describe().round(3).to_string()
    )

# 6. Create comparison chart
print("\n6. Creating SHAP comparison chart...")

plt.figure(figsize=(10, 6))

plt.bar(
    comparison_df["feature"],
    comparison_df["mean_absolute_shap"]
)

plt.title("Mean Absolute SHAP - Waiting Activity Features")
plt.ylabel("Mean Absolute SHAP (hours)")
plt.xlabel("Waiting Activity Feature")
plt.xticks(rotation=15, ha="right")
plt.tight_layout()

chart_path = FIGURE_DIR / "waiting_activity_shap_comparison.png"

plt.savefig(chart_path, dpi=300)
plt.close()

# 7. Create SHAP distribution chart
print("\n7. Creating SHAP distribution chart...")

plt.figure(figsize=(10, 6))

plt.boxplot(
    [
        shap_df[FEATURES[0]],
        shap_df[FEATURES[1]],
    ],
    tick_labels=FEATURES
)

plt.title("SHAP Value Distribution - Waiting Activities")
plt.ylabel("SHAP Value (hours)")
plt.xticks(rotation=15, ha="right")
plt.tight_layout()

distribution_path = (
    FIGURE_DIR / "waiting_activity_shap_distribution.png"
)

plt.savefig(distribution_path, dpi=300)
plt.close()

print("\n========== GENERATED FILES ==========")
print(SHAP_OUTPUT)
print(COMPARISON_OUTPUT)
print(chart_path)
print(distribution_path)

print("\nWaiting activity SHAP analysis completed!")

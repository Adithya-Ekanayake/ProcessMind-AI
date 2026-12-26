
from pathlib import Path

import pandas as pd

from prediction_explainer import PredictionExplainer


PROJECT_ROOT = Path(__file__).resolve().parents[2]

TEST_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "test_dataset.csv"
)

print("Loading test dataset...")

test_df = pd.read_csv(TEST_PATH)

TARGET = "observed_remaining_time_hours"

X_test = test_df.drop(columns=[TARGET])
y_test = test_df[TARGET]

# Select one observation
case_index = 0
input_data = X_test.iloc[[case_index]]

print("\nInitializing prediction explainer...")

explainer = PredictionExplainer()

print("\nGenerating prediction explanation...")

result = explainer.explain(input_data)

actual_hours = float(y_test.iloc[case_index])
predicted_hours = result["predicted_remaining_hours"]

print("\n========== PREDICTION RESULT ==========")

print(f"Actual remaining time: {actual_hours:.2f} hours")
print(f"Predicted remaining time: {predicted_hours:.2f} hours")

print(f"Actual remaining time: {actual_hours / 24:.2f} days")
print(f"Predicted remaining time: {predicted_hours / 24:.2f} days")

print(f"Prediction error: {abs(actual_hours - predicted_hours):.2f} hours")

print("\n========== TOP POSITIVE CONTRIBUTORS ==========")

positive = result["top_contributors"]

positive = positive[
    positive["shap_value"] > 0
]

print(
    positive[
        ["feature", "feature_value", "shap_value"]
    ].head(5).to_string(index=False)
)

print("\n========== TOP NEGATIVE CONTRIBUTORS ==========")

negative = result["top_contributors"]

negative = negative[
    negative["shap_value"] < 0
]

print(
    negative[
        ["feature", "feature_value", "shap_value"]
    ].head(5).to_string(index=False)
)

print("\nPrediction explanation test completed!")

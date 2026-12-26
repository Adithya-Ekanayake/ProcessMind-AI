
from pathlib import Path

import pandas as pd
import shap
from xgboost import XGBRegressor


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "models" / "xgboost_remaining_time.json"


class PredictionExplainer:

    def __init__(self):

        print("Loading XGBoost model...")

        self.model = XGBRegressor()
        self.model.load_model(MODEL_PATH)

        self.explainer = shap.TreeExplainer(self.model)

        print("Prediction explainer initialized!")

    def explain(self, input_data):

        if not isinstance(input_data, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")

        if len(input_data) != 1:
            raise ValueError("Provide exactly one process observation.")

        expected_features = list(self.model.feature_names_in_)

        if list(input_data.columns) != expected_features:
            raise ValueError(
                "Input features do not match the trained model's feature columns."
            )

        if input_data.isnull().sum().sum() > 0:
            raise ValueError("Input contains missing values.")

        predicted_hours = float(self.model.predict(input_data)[0])

        shap_values = self.explainer(input_data)

        contributions = pd.DataFrame({
            "feature": input_data.columns,
            "feature_value": input_data.iloc[0].values,
            "shap_value": shap_values.values[0]
        })

        contributions["direction"] = contributions["shap_value"].apply(
            lambda value: "Increases prediction"
            if value > 0
            else "Decreases prediction"
            if value < 0
            else "No contribution"
        )

        contributions["absolute_shap"] = (
            contributions["shap_value"].abs()
        )

        contributions = contributions.sort_values(
            "absolute_shap",
            ascending=False
        )

        return {
            "predicted_remaining_hours": predicted_hours,
            "predicted_remaining_days": predicted_hours / 24,
            "top_contributors": contributions.head(10).reset_index(drop=True),
            "all_contributions": contributions.reset_index(drop=True)
        }

import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from backend.main import (
    PredictionUnavailableError,
    UnknownCaseError,
    create_app,
)


class FakePredictionService:
    manifest = {"model_name": "test-model"}

    def predict(self, request):
        if request.case_id == "missing":
            raise UnknownCaseError(request.case_id)
        if request.case_id == "unavailable":
            raise PredictionUnavailableError("No eligible prefix.")
        return {
            "case_id": request.case_id,
            "prefix_length": request.prefix_length,
            "as_of": "2017-01-01T00:00:00+00:00",
            "remaining_time_hours": 48.0,
            "remaining_time_days": 2.0,
            "model_name": self.manifest["model_name"],
        }

    def explain(self, request, top_k):
        result = self.predict(request)
        result.update({
            "explanation_output_scale": "log1p(remaining_time_hours)",
            "base_value_log1p_hours": 1.0,
            "predicted_log1p_hours": 2.0,
            "contributions": [
                {
                    "feature": "elapsed_time_hours",
                    "feature_value": 4.0,
                    "shap_value": 1.0,
                    "direction": "increases log1p prediction",
                }
            ][:top_k],
        })
        return result

    def list_cases(self, limit, offset, query):
        return {
            "total": 1,
            "limit": limit,
            "offset": offset,
            "items": [{
                "case_id": "case-1",
                "start_time": "2017-01-01T00:00:00+00:00",
                "end_time": "2017-01-03T00:00:00+00:00",
                "duration_hours": 48.0,
                "total_events": 12,
            }],
        }

    def case_detail(self, case_id):
        if case_id == "missing":
            raise UnknownCaseError(case_id)
        return {
            "case": {
                "case_id": case_id,
                "start_time": "2017-01-01T00:00:00+00:00",
                "end_time": "2017-01-03T00:00:00+00:00",
                "duration_hours": 48.0,
                "total_events": 1,
            },
            "events": [{
                "activity": "A_Create Application",
                "timestamp": "2017-01-01T00:00:00+00:00",
            }],
        }

    def process_statistics(self):
        return {
            "case_count": 1,
            "event_count": 12,
            "activity_count": 3,
            "median_case_duration_hours": 48.0,
            "start_time": "2017-01-01T00:00:00+00:00",
            "end_time": "2017-01-03T00:00:00+00:00",
            "most_common_activities": [],
        }

    def process_bottlenecks(self, limit, minimum_observations):
        return {
            "minimum_observations": minimum_observations,
            "items": [{
                "activity": "W_Call after offers",
                "observations": 30,
                "average_waiting_hours": 12.0,
                "median_waiting_hours": 4.0,
                "p95_waiting_hours": 48.0,
                "waits_over_7_days": 1,
            }][:limit],
        }

    def process_map(self, limit):
        return {
            "nodes": [
                {"id": 0, "activity": "A", "event_count": 100},
                {"id": 1, "activity": "B", "event_count": 50},
            ],
            "edges": [{
                "source": 0,
                "target": 1,
                "count": 25,
                "source_activity": "A",
                "target_activity": "B",
            }][:limit],
        }

    def model_performance(self):
        return {
            "model_name": "test-model",
            "selection_metric": "validation_mae_hours",
            "validation_metrics": {
                "mae_hours": 189.5,
                "rmse_hours": 268.99,
                "r2": 0.27,
            },
            "baselines": [],
            "validation_candidates": [],
            "final_training_rows": 100,
            "final_training_cases": 10,
            "limitations": ["validation only"],
        }


class BackendApiTests(unittest.TestCase):
    def setUp(self):
        self.client_context = TestClient(
            create_app(service=FakePredictionService())
        )
        self.client = self.client_context.__enter__()

    def tearDown(self):
        self.client_context.__exit__(None, None, None)

    def test_health_and_prediction_endpoints(self):
        health = self.client.get("/health")
        self.assertEqual(health.status_code, 200)
        self.assertTrue(health.json()["model_ready"])

        prediction = self.client.post(
            "/predict/remaining-time",
            json={"case_id": "case-1", "prefix_length": 10},
        )
        self.assertEqual(prediction.status_code, 200)
        self.assertEqual(
            prediction.json()["remaining_time_hours"],
            48.0,
        )
        self.assertNotIn("actual_remaining_time_hours", prediction.json())

    def test_prediction_request_validation_and_errors(self):
        unsupported = self.client.post(
            "/predict/remaining-time",
            json={"case_id": "case-1", "prefix_length": 4},
        )
        self.assertEqual(unsupported.status_code, 422)

        extra_input = self.client.post(
            "/predict/remaining-time",
            json={
                "case_id": "case-1",
                "prefix_length": 10,
                "actual_remaining_time_hours": 24,
            },
        )
        self.assertEqual(extra_input.status_code, 422)

        unknown_case = self.client.post(
            "/predict/remaining-time",
            json={"case_id": "missing", "prefix_length": 10},
        )
        self.assertEqual(unknown_case.status_code, 404)

        unavailable_prefix = self.client.post(
            "/predict/remaining-time",
            json={"case_id": "unavailable", "prefix_length": 10},
        )
        self.assertEqual(unavailable_prefix.status_code, 422)

    def test_explanation_case_and_process_endpoints(self):
        explanation = self.client.post(
            "/predictions/explain?top_k=1",
            json={"case_id": "case-1", "prefix_length": 10},
        )
        self.assertEqual(explanation.status_code, 200)
        self.assertEqual(len(explanation.json()["contributions"]), 1)
        self.assertEqual(
            explanation.json()["explanation_output_scale"],
            "log1p(remaining_time_hours)",
        )

        cases = self.client.get("/cases?limit=5&offset=0")
        self.assertEqual(cases.status_code, 200)
        self.assertEqual(cases.json()["items"][0]["case_id"], "case-1")

        case = self.client.get("/cases/case-1")
        self.assertEqual(case.status_code, 200)
        self.assertEqual(len(case.json()["events"]), 1)

        statistics = self.client.get("/process/statistics")
        self.assertEqual(statistics.status_code, 200)
        self.assertEqual(statistics.json()["case_count"], 1)

        bottlenecks = self.client.get(
            "/process/bottlenecks?limit=1&minimum_observations=10"
        )
        self.assertEqual(bottlenecks.status_code, 200)
        self.assertEqual(len(bottlenecks.json()["items"]), 1)

        process_map = self.client.get("/process/map?limit=5")
        self.assertEqual(process_map.status_code, 200)
        self.assertEqual(process_map.json()["edges"][0]["count"], 25)

        performance = self.client.get("/model/performance")
        self.assertEqual(performance.status_code, 200)
        self.assertEqual(
            performance.json()["validation_metrics"]["mae_hours"],
            189.5,
        )
        self.assertTrue(performance.json()["limitations"])

    def test_health_reports_missing_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            client = TestClient(create_app(project_root=Path(directory)))
            response = client.get("/health")

        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["detail"]["status"], "not_ready")


if __name__ == "__main__":
    unittest.main()

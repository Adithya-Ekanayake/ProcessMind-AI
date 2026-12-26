import unittest

import pandas as pd

from src.feature_engineering.prediction_time_features import (
    build_prediction_time_features,
)


class PredictionTimeFeaturesTests(unittest.TestCase):
    def setUp(self):
        self.events = pd.DataFrame([
            ("case-a", "A", "2020-01-01T00:00:00Z"),
            ("case-a", "B", "2020-01-01T12:00:00Z"),
            ("case-a", "A_Accepted", "2020-01-01T13:00:00Z"),
            ("case-a", "C", "2020-01-02T12:01:00Z"),
            ("case-b", "D", "2020-01-01T12:00:00Z"),
            ("case-b", "E", "2020-01-02T12:00:00Z"),
        ], columns=["case_id", "activity", "timestamp"])

        self.prefixes = pd.DataFrame([
            ("case-a", 2, "2020-01-01T12:00:00Z"),
            ("case-a", 4, "2020-01-02T12:01:00Z"),
        ], columns=["case_id", "prefix_length", "prefix_end_time"])

    def test_features_use_only_events_available_at_prefix(self):
        features = build_prediction_time_features(
            self.events,
            self.prefixes,
        ).set_index("prefix_length")

        first_prefix = features.loc[2]
        self.assertEqual(first_prefix["prefix_activity_count_A"], 1)
        self.assertEqual(first_prefix["prefix_activity_count_B"], 1)
        self.assertNotIn(
            "prefix_activity_count_A_Accepted",
            features.columns,
        )
        self.assertEqual(first_prefix["workload_events_last_24h"], 1)
        self.assertEqual(first_prefix["calendar_year"], 2020)
        self.assertAlmostEqual(first_prefix["calendar_hour_cos"], -1)

        later_prefix = features.loc[4]
        self.assertEqual(later_prefix["workload_events_last_24h"], 2)
        self.assertEqual(later_prefix["workload_events_last_7d"], 5)

    def test_rejects_prefix_timestamp_from_future_event(self):
        invalid_prefixes = self.prefixes.copy()
        invalid_prefixes.loc[0, "prefix_end_time"] = (
            "2020-01-01T13:00:00Z"
        )

        with self.assertRaisesRegex(
            ValueError,
            "Prefix end time does not match observed events",
        ):
            build_prediction_time_features(
                self.events,
                invalid_prefixes,
            )


if __name__ == "__main__":
    unittest.main()

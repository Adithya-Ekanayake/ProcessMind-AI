from contextlib import asynccontextmanager
import json
from pathlib import Path as FilePath
from typing import Annotated

import numpy as np
import pandas as pd
import shap
from fastapi import Depends, FastAPI, HTTPException, Path, Query, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator
from xgboost import XGBRegressor


PROJECT_ROOT = FilePath(__file__).resolve().parents[1]
SUPPORTED_PREFIX_LENGTHS = {3, 5, 10, 15, 20, 25, 30, 35, 40}
EVENT_COLUMNS = ["case_id", "activity", "timestamp"]


class UnknownCaseError(Exception):
    pass


class PredictionUnavailableError(Exception):
    pass


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(min_length=1, max_length=128)
    prefix_length: int = Field(ge=3, le=40)

    @field_validator("case_id")
    @classmethod
    def validate_case_id(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("case_id must not be blank.")
        if value != value.strip():
            raise ValueError("case_id must not contain surrounding whitespace.")
        return value

    @field_validator("prefix_length")
    @classmethod
    def validate_prefix_length(cls, value: int) -> int:
        if value not in SUPPORTED_PREFIX_LENGTHS:
            raise ValueError(
                "prefix_length must be one of "
                f"{sorted(SUPPORTED_PREFIX_LENGTHS)}."
            )
        return value


class FeatureContribution(BaseModel):
    feature: str
    feature_value: float
    shap_value: float
    direction: str


class PredictionResponse(BaseModel):
    case_id: str
    prefix_length: int
    as_of: str
    remaining_time_hours: float
    remaining_time_days: float
    model_name: str


class ExplanationResponse(PredictionResponse):
    explanation_output_scale: str
    base_value_log1p_hours: float
    predicted_log1p_hours: float
    contributions: list[FeatureContribution]


class CaseSummary(BaseModel):
    case_id: str
    start_time: str
    end_time: str
    duration_hours: float
    total_events: int


class CaseListResponse(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[CaseSummary]


class CaseEvent(BaseModel):
    activity: str
    timestamp: str


class CaseDetailResponse(BaseModel):
    case: CaseSummary
    events: list[CaseEvent]


class ProcessStatisticsResponse(BaseModel):
    case_count: int
    event_count: int
    activity_count: int
    median_case_duration_hours: float
    start_time: str
    end_time: str
    most_common_activities: list[dict]


class BottleneckResponse(BaseModel):
    minimum_observations: int
    items: list[dict]


class ProcessMapResponse(BaseModel):
    nodes: list[dict]
    edges: list[dict]


class ModelPerformanceResponse(BaseModel):
    model_name: str
    selection_metric: str
    validation_metrics: dict
    baselines: list[dict]
    validation_candidates: list[dict]
    final_training_rows: int
    final_training_cases: int
    limitations: list[str]


class PredictionService:
    def __init__(
        self,
        model: XGBRegressor,
        manifest: dict,
        features: pd.DataFrame,
        events: pd.DataFrame,
        cases: pd.DataFrame,
    ) -> None:
        self.model = model
        self.manifest = manifest
        self.feature_names = list(manifest["feature_names"])
        self.explainer = shap.TreeExplainer(model)

        if not self.feature_names:
            raise ValueError("Model manifest contains no feature names.")

        if self.manifest.get("target_transform") != "log1p":
            raise ValueError("Unsupported model target transform.")

        if self.manifest.get("output_unit") != "hours":
            raise ValueError("Unsupported model prediction unit.")

        if list(features.columns) != [
            "case_id",
            "case_prefix_length",
        ] + self.feature_names:
            raise ValueError(
                "Cached prediction features do not match the model manifest."
            )

        if features.duplicated(
            subset=["case_id", "case_prefix_length"]
        ).any():
            raise ValueError("Duplicate case-prefix feature rows detected.")

        features = features.copy()
        if features[
            ["case_id", "case_prefix_length"]
        ].isna().any().any():
            raise ValueError("Feature-cache keys contain missing values.")
        features["case_id"] = features["case_id"].astype(str)
        features["case_prefix_length"] = pd.to_numeric(
            features["case_prefix_length"],
            errors="raise",
        ).astype(int)
        if not features["case_prefix_length"].isin(
            SUPPORTED_PREFIX_LENGTHS
        ).all():
            raise ValueError(
                "Feature cache contains unsupported prefix lengths."
            )
        numeric_features = features[self.feature_names].to_numpy(dtype=float)
        if not np.isfinite(numeric_features).all():
            raise ValueError(
                "Cached prediction features contain invalid values."
            )

        self.features = features.set_index(
            ["case_id", "case_prefix_length"]
        )[self.feature_names]

        events = events[EVENT_COLUMNS].copy()
        if events.isna().any().any():
            raise ValueError("Event log contains missing values.")
        events["case_id"] = events["case_id"].astype(str)
        events["timestamp"] = pd.to_datetime(
            events["timestamp"],
            utc=True,
            errors="raise",
        )
        self.events = events.sort_values(
            ["case_id", "timestamp"]
        ).reset_index(drop=True)
        self.event_positions = {
            case_id: positions
            for case_id, positions in self.events.groupby(
                "case_id",
                sort=False,
            ).indices.items()
        }

        case_columns = [
            "case_id",
            "start_time",
            "end_time",
            "duration_hours",
            "total_events",
        ]
        required_case_columns = set(case_columns)
        missing_case_columns = (
            required_case_columns - set(cases.columns)
        )
        if missing_case_columns:
            raise ValueError(
                "Case durations are missing columns: "
                f"{sorted(missing_case_columns)}"
            )

        cases = cases[case_columns].copy()
        if cases.isna().any().any():
            raise ValueError("Case durations contain missing values.")
        cases["case_id"] = cases["case_id"].astype(str)
        cases["start_time"] = pd.to_datetime(
            cases["start_time"],
            utc=True,
            errors="raise",
        )
        cases["end_time"] = pd.to_datetime(
            cases["end_time"],
            utc=True,
            errors="raise",
        )
        if cases["case_id"].duplicated().any():
            raise ValueError("Duplicate case summaries detected.")
        if not np.isfinite(
            cases[["duration_hours", "total_events"]].to_numpy(
                dtype=float
            )
        ).all():
            raise ValueError("Case summaries contain invalid numeric values.")
        if (cases["duration_hours"] < 0).any() or (
            cases["total_events"] <= 0
        ).any():
            raise ValueError("Case durations or event counts are invalid.")

        cases = cases.set_index("case_id").sort_values("start_time")
        if set(cases.index) != set(self.event_positions):
            raise ValueError(
                "Event-log cases do not match case-duration summaries."
            )
        event_counts = self.events.groupby("case_id").size()
        if not event_counts.sort_index().equals(
            cases["total_events"].astype(int).sort_index()
        ):
            raise ValueError(
                "Case event counts do not match the event log."
            )
        if not set(self.features.index.get_level_values("case_id")).issubset(
            set(cases.index)
        ):
            raise ValueError(
                "Prediction features reference unknown cases."
            )
        self.cases = cases
        self.bottlenecks = self._build_bottlenecks()
        self.transitions = self._build_transitions()

        self.statistics = {
            "case_count": int(len(cases)),
            "event_count": int(len(self.events)),
            "activity_count": int(self.events["activity"].nunique()),
            "median_case_duration_hours": float(
                cases["duration_hours"].median()
            ),
            "start_time": self.events["timestamp"].min().isoformat(),
            "end_time": self.events["timestamp"].max().isoformat(),
            "most_common_activities": [
                {
                    "activity": str(activity),
                    "event_count": int(count),
                }
                for activity, count in (
                    self.events["activity"].value_counts().head(10).items()
                )
            ],
        }

    @classmethod
    def from_local_files(
        cls,
        project_root: FilePath = PROJECT_ROOT,
    ) -> "PredictionService":
        model_path = project_root / "models" / (
            "processmind_remaining_time.json"
        )
        manifest_path = project_root / "models" / (
            "processmind_model_manifest.json"
        )
        features_path = project_root / "data" / "processed" / (
            "prediction_features.csv"
        )
        event_path = project_root / "data" / "processed" / (
            "event_log_clean.csv"
        )
        durations_path = project_root / "data" / "processed" / (
            "case_durations.csv"
        )

        for path in [
            model_path,
            manifest_path,
            features_path,
            event_path,
            durations_path,
        ]:
            if not path.is_file():
                raise FileNotFoundError(
                    f"Required serving artifact is missing: {path}"
                )

        manifest = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )
        required_manifest_fields = {
            "model_name",
            "target_transform",
            "output_unit",
            "feature_names",
            "selection_metric",
            "validation_metrics",
            "baselines",
            "validation_candidates",
            "training_rows",
            "training_cases",
            "limitations",
        }
        missing_manifest_fields = (
            required_manifest_fields - set(manifest)
        )
        if missing_manifest_fields:
            raise ValueError(
                "Model manifest is missing fields: "
                f"{sorted(missing_manifest_fields)}"
            )

        model = XGBRegressor()
        model.load_model(model_path)
        model_feature_names = model.get_booster().feature_names
        if model_feature_names != manifest["feature_names"]:
            raise ValueError(
                "Model feature names do not match the model manifest."
            )

        features = pd.read_csv(
            features_path,
            dtype={"case_id": str},
        )
        events = pd.read_csv(
            event_path,
            usecols=[
                "case:concept:name",
                "concept:name",
                "time:timestamp",
            ],
        ).rename(
            columns={
                "case:concept:name": "case_id",
                "concept:name": "activity",
                "time:timestamp": "timestamp",
            }
        )
        cases = pd.read_csv(
            durations_path,
            usecols=[
                "case:concept:name",
                "start_time",
                "end_time",
                "duration_hours",
                "total_events",
            ],
        ).rename(
            columns={"case:concept:name": "case_id"}
        )

        return cls(model, manifest, features, events, cases)

    def _build_bottlenecks(self) -> pd.DataFrame:
        intervals = self.events[EVENT_COLUMNS].copy()
        grouped = intervals.groupby("case_id", sort=False)
        intervals["previous_activity"] = grouped["activity"].shift(1)
        intervals["previous_timestamp"] = grouped["timestamp"].shift(1)
        intervals["waiting_hours"] = (
            intervals["timestamp"] - intervals["previous_timestamp"]
        ).dt.total_seconds() / 3600
        intervals = intervals.dropna(
            subset=["previous_activity", "waiting_hours"]
        )

        summary = intervals.groupby("previous_activity")[
            "waiting_hours"
        ].agg(
            observations="count",
            average_waiting_hours="mean",
            median_waiting_hours="median",
            p95_waiting_hours=lambda values: values.quantile(0.95),
            waits_over_7_days=lambda values: int(
                (values > 7 * 24).sum()
            ),
        )
        return (
            summary.reset_index()
            .rename(columns={"previous_activity": "activity"})
            .sort_values(
                ["average_waiting_hours", "observations"],
                ascending=[False, False],
            )
            .reset_index(drop=True)
        )

    def _build_transitions(self) -> pd.DataFrame:
        transitions = self.events[["case_id", "activity"]].copy()
        transitions["next_activity"] = transitions.groupby(
            "case_id",
            sort=False,
        )["activity"].shift(-1)
        transitions = transitions.dropna(subset=["next_activity"])
        return (
            transitions.groupby(
                ["activity", "next_activity"],
                as_index=False,
            )
            .size()
            .rename(columns={
                "activity": "source_activity",
                "next_activity": "target_activity",
                "size": "count",
            })
            .sort_values(
                ["count", "source_activity", "target_activity"],
                ascending=[False, True, True],
            )
            .reset_index(drop=True)
        )

    def _feature_row(
        self,
        case_id: str,
        prefix_length: int,
    ) -> tuple[pd.DataFrame, str]:
        if case_id not in self.cases.index:
            raise UnknownCaseError(case_id)

        positions = self.event_positions[case_id]
        if prefix_length > len(positions):
            raise PredictionUnavailableError(
                "The case has fewer observed events than prefix_length."
            )

        key = (case_id, prefix_length)
        if key not in self.features.index:
            raise PredictionUnavailableError(
                "No eligible training-schema prefix exists for this case."
            )

        values = self.features.loc[key]
        feature_row = pd.DataFrame(
            [values.to_numpy(dtype=float)],
            columns=self.feature_names,
        )
        as_of = self.events.iloc[
            positions[prefix_length - 1]
        ]["timestamp"].isoformat()
        return feature_row, as_of

    def _prediction(
        self,
        feature_row: pd.DataFrame,
    ) -> tuple[float, float]:
        predicted_log_hours = float(
            self.model.predict(feature_row)[0]
        )
        if not np.isfinite(predicted_log_hours):
            raise RuntimeError("Model returned a non-finite prediction.")

        remaining_hours = float(np.expm1(predicted_log_hours))
        if not np.isfinite(remaining_hours):
            raise RuntimeError("Model returned an invalid hour prediction.")

        return predicted_log_hours, max(remaining_hours, 0.0)

    def predict(self, request: PredictionRequest) -> dict:
        feature_row, as_of = self._feature_row(
            request.case_id,
            request.prefix_length,
        )
        _, remaining_hours = self._prediction(feature_row)
        return {
            "case_id": request.case_id,
            "prefix_length": request.prefix_length,
            "as_of": as_of,
            "remaining_time_hours": remaining_hours,
            "remaining_time_days": remaining_hours / 24,
            "model_name": self.manifest["model_name"],
        }

    def explain(
        self,
        request: PredictionRequest,
        top_k: int,
    ) -> dict:
        feature_row, as_of = self._feature_row(
            request.case_id,
            request.prefix_length,
        )
        predicted_log_hours, remaining_hours = self._prediction(
            feature_row
        )
        explanation = self.explainer(feature_row)
        shap_values = np.asarray(
            explanation.values,
            dtype=float,
        ).reshape(-1)
        base_value = float(
            np.asarray(explanation.base_values, dtype=float).reshape(-1)[0]
        )

        if len(shap_values) != len(self.feature_names):
            raise RuntimeError(
                "SHAP returned an unexpected number of contributions."
            )
        if not np.isclose(
            base_value + shap_values.sum(),
            predicted_log_hours,
            rtol=1e-4,
            atol=1e-4,
        ):
            raise RuntimeError(
                "SHAP contributions do not sum to the model output."
            )

        order = np.argsort(np.abs(shap_values))[::-1][:top_k]
        contributions = []
        for position in order:
            value = float(shap_values[position])
            contributions.append({
                "feature": self.feature_names[position],
                "feature_value": float(
                    feature_row.iloc[0, position]
                ),
                "shap_value": value,
                "direction": (
                    "increases log1p prediction"
                    if value > 0
                    else "decreases log1p prediction"
                    if value < 0
                    else "no contribution"
                ),
            })

        return {
            "case_id": request.case_id,
            "prefix_length": request.prefix_length,
            "as_of": as_of,
            "remaining_time_hours": remaining_hours,
            "remaining_time_days": remaining_hours / 24,
            "model_name": self.manifest["model_name"],
            "explanation_output_scale": "log1p(remaining_time_hours)",
            "base_value_log1p_hours": base_value,
            "predicted_log1p_hours": predicted_log_hours,
            "contributions": contributions,
        }

    def list_cases(
        self,
        limit: int,
        offset: int,
        query: str | None,
    ) -> dict:
        cases = self.cases
        if query:
            matching = cases.index.to_series().str.contains(
                query,
                case=False,
                regex=False,
            )
            cases = cases.loc[matching.to_numpy()]

        items = [
            {
                "case_id": str(row["case_id"]),
                "start_time": row["start_time"].isoformat(),
                "end_time": row["end_time"].isoformat(),
                "duration_hours": float(row["duration_hours"]),
                "total_events": int(row["total_events"]),
            }
            for row in (
                cases.iloc[offset:offset + limit]
                .reset_index()
                .to_dict(orient="records")
            )
        ]
        return {
            "total": int(len(cases)),
            "limit": limit,
            "offset": offset,
            "items": items,
        }

    def case_detail(self, case_id: str) -> dict:
        if case_id not in self.cases.index:
            raise UnknownCaseError(case_id)

        summary = self.cases.loc[case_id]
        case_summary = {
            "case_id": case_id,
            "start_time": summary["start_time"].isoformat(),
            "end_time": summary["end_time"].isoformat(),
            "duration_hours": float(summary["duration_hours"]),
            "total_events": int(summary["total_events"]),
        }
        events = self.events.iloc[self.event_positions[case_id]]
        return {
            "case": case_summary,
            "events": [
                {
                    "activity": str(row.activity),
                    "timestamp": row.timestamp.isoformat(),
                }
                for row in events.itertuples(index=False)
            ],
        }

    def process_statistics(self) -> dict:
        return self.statistics

    def process_bottlenecks(
        self,
        limit: int,
        minimum_observations: int,
    ) -> dict:
        filtered = self.bottlenecks[
            self.bottlenecks["observations"] >= minimum_observations
        ].head(limit)
        return {
            "minimum_observations": minimum_observations,
            "items": filtered.to_dict(orient="records"),
        }

    def process_map(self, limit: int) -> dict:
        edges = self.transitions.head(limit)
        activities = sorted(
            set(edges["source_activity"])
            | set(edges["target_activity"])
        )
        node_index = {
            activity: position
            for position, activity in enumerate(activities)
        }
        activity_counts = self.events["activity"].value_counts()
        nodes = [
            {
                "id": node_index[activity],
                "activity": activity,
                "event_count": int(activity_counts[activity]),
            }
            for activity in activities
        ]
        edge_items = [
            {
                "source": node_index[row.source_activity],
                "target": node_index[row.target_activity],
                "count": int(row.count),
                "source_activity": row.source_activity,
                "target_activity": row.target_activity,
            }
            for row in edges.itertuples(index=False)
        ]
        return {"nodes": nodes, "edges": edge_items}

    def model_performance(self) -> dict:
        return {
            "model_name": self.manifest["model_name"],
            "selection_metric": self.manifest["selection_metric"],
            "validation_metrics": self.manifest["validation_metrics"],
            "baselines": self.manifest["baselines"],
            "validation_candidates": self.manifest[
                "validation_candidates"
            ],
            "final_training_rows": self.manifest["training_rows"],
            "final_training_cases": self.manifest["training_cases"],
            "limitations": self.manifest["limitations"],
        }


def create_app(
    service: PredictionService | None = None,
    project_root: FilePath = PROJECT_ROOT,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.service is None:
            try:
                app.state.service = PredictionService.from_local_files(
                    project_root
                )
            except FileNotFoundError as error:
                app.state.load_error = str(error)
        yield

    app = FastAPI(
        title="ProcessMind AI",
        description="Remaining-time prediction and process analytics API.",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.service = service
    app.state.load_error = None

    def get_service(request: Request) -> PredictionService:
        loaded_service = request.app.state.service
        if loaded_service is None:
            raise HTTPException(
                status_code=503,
                detail={
                    "status": "not_ready",
                    "reason": request.app.state.load_error
                    or "Serving artifacts are unavailable.",
                },
            )
        return loaded_service

    @app.get("/health")
    def health(
        current_service: Annotated[
            PredictionService,
            Depends(get_service),
        ],
    ) -> dict:
        return {
            "status": "ok",
            "model_ready": True,
            "model_name": current_service.manifest["model_name"],
        }

    @app.post(
        "/predict/remaining-time",
        response_model=PredictionResponse,
    )
    def predict_remaining_time(
        prediction_request: PredictionRequest,
        current_service: Annotated[
            PredictionService,
            Depends(get_service),
        ],
    ) -> dict:
        try:
            return current_service.predict(prediction_request)
        except UnknownCaseError as error:
            raise HTTPException(
                status_code=404,
                detail="Unknown case_id.",
            ) from error
        except PredictionUnavailableError as error:
            raise HTTPException(
                status_code=422,
                detail=str(error),
            ) from error

    @app.post(
        "/predictions/explain",
        response_model=ExplanationResponse,
    )
    def explain_prediction(
        prediction_request: PredictionRequest,
        current_service: Annotated[
            PredictionService,
            Depends(get_service),
        ],
        top_k: Annotated[int, Query(ge=1, le=20)] = 10,
    ) -> dict:
        try:
            return current_service.explain(
                prediction_request,
                top_k,
            )
        except UnknownCaseError as error:
            raise HTTPException(
                status_code=404,
                detail="Unknown case_id.",
            ) from error
        except PredictionUnavailableError as error:
            raise HTTPException(
                status_code=422,
                detail=str(error),
            ) from error

    @app.get("/cases", response_model=CaseListResponse)
    def list_cases(
        current_service: Annotated[
            PredictionService,
            Depends(get_service),
        ],
        limit: Annotated[int, Query(ge=1, le=100)] = 25,
        offset: Annotated[int, Query(ge=0)] = 0,
        query: Annotated[str | None, Query(max_length=128)] = None,
    ) -> dict:
        return current_service.list_cases(limit, offset, query)

    @app.get(
        "/cases/{case_id}",
        response_model=CaseDetailResponse,
    )
    def get_case(
        case_id: Annotated[str, Path(min_length=1, max_length=128)],
        current_service: Annotated[
            PredictionService,
            Depends(get_service),
        ],
    ) -> dict:
        try:
            return current_service.case_detail(case_id)
        except UnknownCaseError as error:
            raise HTTPException(
                status_code=404,
                detail="Unknown case_id.",
            ) from error

    @app.get(
        "/process/statistics",
        response_model=ProcessStatisticsResponse,
    )
    def process_statistics(
        current_service: Annotated[
            PredictionService,
            Depends(get_service),
        ],
    ) -> dict:
        return current_service.process_statistics()

    @app.get(
        "/process/bottlenecks",
        response_model=BottleneckResponse,
    )
    def process_bottlenecks(
        current_service: Annotated[
            PredictionService,
            Depends(get_service),
        ],
        limit: Annotated[int, Query(ge=1, le=50)] = 10,
        minimum_observations: Annotated[
            int,
            Query(ge=1),
        ] = 25,
    ) -> dict:
        return current_service.process_bottlenecks(
            limit,
            minimum_observations,
        )

    @app.get(
        "/process/map",
        response_model=ProcessMapResponse,
    )
    def process_map(
        current_service: Annotated[
            PredictionService,
            Depends(get_service),
        ],
        limit: Annotated[int, Query(ge=1, le=100)] = 30,
    ) -> dict:
        return current_service.process_map(limit)

    @app.get(
        "/model/performance",
        response_model=ModelPerformanceResponse,
    )
    def model_performance(
        current_service: Annotated[
            PredictionService,
            Depends(get_service),
        ],
    ) -> dict:
        return current_service.model_performance()

    return app


app = create_app()
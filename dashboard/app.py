import json
import os
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


API_BASE_URL = os.environ.get(
    "PROCESSMIND_API_URL",
    "http://127.0.0.1:8000",
).rstrip("/")
API_TIMEOUT_SECONDS = 15
PREFIX_LENGTHS = [3, 5, 10, 15, 20, 25, 30, 35, 40]


class ApiError(RuntimeError):
    pass


def _request_json(
    method: str,
    path: str,
    params: dict | None = None,
    payload: dict | None = None,
) -> dict:
    query = f"?{urlencode(params)}" if params else ""
    url = f"{API_BASE_URL}/{path.lstrip('/')}{query}"
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    request = Request(
        url,
        data=body,
        method=method,
        headers={"Content-Type": "application/json"},
    )

    try:
        with urlopen(request, timeout=API_TIMEOUT_SECONDS) as response:
            content = response.read().decode("utf-8")
    except HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise ApiError(
            f"API returned HTTP {error.code}: {detail}"
        ) from error
    except URLError as error:
        raise ApiError(
            f"Cannot reach the API at {API_BASE_URL}: {error.reason}"
        ) from error
    except TimeoutError as error:
        raise ApiError(
            f"API request timed out after {API_TIMEOUT_SECONDS} seconds."
        ) from error

    try:
        result = json.loads(content)
    except json.JSONDecodeError as error:
        raise ApiError("API returned invalid JSON.") from error

    if not isinstance(result, dict):
        raise ApiError("API returned an unexpected response shape.")
    return result


@st.cache_data(ttl=30, show_spinner=False)
def _get_json(path: str, params: dict | None = None) -> dict:
    return _request_json("GET", path, params=params)


def _show_api_error(error: ApiError) -> None:
    st.error(str(error))
    st.caption(
        "Start the FastAPI backend after generating its local model artifacts."
    )
    st.code(
        "python -m src.models.train_serving_model\n"
        "python -m uvicorn backend.main:app --reload",
        language="powershell",
    )
    st.stop()


def _render_overview() -> None:
    st.title("Process overview")
    st.write(
        "A live summary of the BPI Challenge 2017 event log served by the API."
    )

    try:
        health = _get_json("/health")
        statistics = _get_json("/process/statistics")
    except ApiError as error:
        _show_api_error(error)

    st.success(f"API connected · {health['model_name']}")
    metrics = st.columns(4)
    metrics[0].metric("Cases", f"{statistics['case_count']:,}")
    metrics[1].metric("Events", f"{statistics['event_count']:,}")
    metrics[2].metric("Activities", f"{statistics['activity_count']:,}")
    metrics[3].metric(
        "Median case duration",
        f"{statistics['median_case_duration_hours'] / 24:,.1f} days",
    )

    st.subheader("Most frequent activities")
    activities = pd.DataFrame(statistics["most_common_activities"])
    if activities.empty:
        st.info("The API returned no activity counts.")
    else:
        chart = px.bar(
            activities.sort_values("event_count"),
            x="event_count",
            y="activity",
            orientation="h",
            color_discrete_sequence=["#167d83"],
            labels={
                "event_count": "Events",
                "activity": "Activity",
            },
        )
        chart.update_layout(
            height=420,
            margin=dict(l=10, r=10, t=20, b=10),
            yaxis_title=None,
            xaxis_title="Events",
        )
        st.plotly_chart(chart, width="stretch")

    st.caption(
        f"Event-time coverage: {statistics['start_time']} to "
        f"{statistics['end_time']} · metrics are calculated from the local "
        "event log."
    )


def _render_process() -> None:
    st.title("Process map & bottlenecks")
    st.write(
        "The map shows the most common directly-follows transitions. "
        "Bottleneck waits are attributed to the preceding activity."
    )

    try:
        process_map = _get_json("/process/map", {"limit": 30})
        bottleneck_data = _get_json(
            "/process/bottlenecks",
            {"limit": 15, "minimum_observations": 100},
        )
    except ApiError as error:
        _show_api_error(error)

    nodes = process_map["nodes"]
    edges = process_map["edges"]
    if not nodes or not edges:
        st.info("The API returned no process transitions.")
    else:
        sankey = go.Figure(
            go.Sankey(
                arrangement="snap",
                node={
                    "label": [node["activity"] for node in nodes],
                    "customdata": [
                        node["event_count"] for node in nodes
                    ],
                    "hovertemplate": (
                        "%{label}<br>Events: %{customdata}<extra></extra>"
                    ),
                    "pad": 18,
                    "thickness": 18,
                    "color": "#167d83",
                    "line": {"color": "#d8e5e5", "width": 0.6},
                },
                link={
                    "source": [edge["source"] for edge in edges],
                    "target": [edge["target"] for edge in edges],
                    "value": [edge["count"] for edge in edges],
                    "customdata": [
                        edge["count"] for edge in edges
                    ],
                    "hovertemplate": (
                        "%{source.label} → %{target.label}<br>"
                        "Transitions: %{value}<extra></extra>"
                    ),
                    "color": "rgba(22, 125, 131, 0.25)",
                },
            )
        )
        sankey.update_layout(
            height=560,
            margin=dict(l=10, r=10, t=10, b=10),
            font=dict(size=12),
        )
        st.plotly_chart(sankey, width="stretch")
        st.caption(
            "Transition width represents frequency; this is a frequency map, "
            "not a causal process model."
        )

    st.subheader("Longest average waits")
    bottlenecks = pd.DataFrame(bottleneck_data["items"])
    if bottlenecks.empty:
        st.info("No activities met the minimum observation threshold.")
    else:
        st.dataframe(
            bottlenecks,
            hide_index=True,
            width="stretch",
            column_config={
                "activity": "Preceding activity",
                "observations": st.column_config.NumberColumn(
                    "Observed waits",
                    format="%d",
                ),
                "average_waiting_hours": st.column_config.NumberColumn(
                    "Average wait (hours)",
                    format="%.1f",
                ),
                "median_waiting_hours": st.column_config.NumberColumn(
                    "Median wait (hours)",
                    format="%.1f",
                ),
                "p95_waiting_hours": st.column_config.NumberColumn(
                    "95th percentile (hours)",
                    format="%.1f",
                ),
                "waits_over_7_days": st.column_config.NumberColumn(
                    "Waits > 7 days",
                    format="%d",
                ),
            },
        )


def _render_case_prediction() -> None:
    st.title("Case prediction")
    st.write(
        "Search the local log, choose an observed prefix, and inspect the "
        "remaining-time estimate and its SHAP explanation."
    )

    if "case_search_results" not in st.session_state:
        st.session_state["case_search_results"] = []
    if "case_search_submitted" not in st.session_state:
        st.session_state["case_search_submitted"] = False

    with st.form("case_search"):
        case_query = st.text_input(
            "Search by case ID",
            placeholder="For example, Application_1000086665",
        )
        search_submitted = st.form_submit_button("Find cases")

    if search_submitted:
        try:
            response = _get_json(
                "/cases",
                {"limit": 50, "offset": 0, "query": case_query},
            )
        except ApiError as error:
            _show_api_error(error)
        st.session_state["case_search_results"] = response["items"]
        st.session_state["case_search_submitted"] = True

    matches = st.session_state["case_search_results"]
    if not matches:
        if st.session_state["case_search_submitted"]:
            st.info("No cases matched that search.")
        else:
            st.info("Search for a case ID to begin.")
        return

    case_ids = [item["case_id"] for item in matches]
    selected_case_id = st.selectbox("Matching cases", case_ids)
    prefix_length = st.selectbox(
        "Observed prefix length",
        PREFIX_LENGTHS,
        index=2,
    )

    case_summary = next(
        item for item in matches
        if item["case_id"] == selected_case_id
    )
    summary_columns = st.columns(3)
    summary_columns[0].metric(
        "Events in case",
        f"{case_summary['total_events']:,}",
    )
    summary_columns[1].metric(
        "Observed case duration",
        f"{case_summary['duration_hours'] / 24:,.1f} days",
    )
    summary_columns[2].metric(
        "Case started",
        case_summary["start_time"][:10],
    )

    button_columns = st.columns(2)
    predict_clicked = button_columns[0].button(
        "Predict remaining time",
        type="primary",
        width="stretch",
    )
    explain_clicked = button_columns[1].button(
        "Explain with SHAP",
        width="stretch",
    )

    request_payload = {
        "case_id": selected_case_id,
        "prefix_length": prefix_length,
    }
    if predict_clicked:
        st.session_state.pop("last_prediction", None)
        try:
            st.session_state["last_prediction"] = _request_json(
                "POST",
                "/predict/remaining-time",
                payload=request_payload,
            )
        except ApiError as error:
            st.error(str(error))

    if explain_clicked:
        st.session_state.pop("last_explanation", None)
        try:
            st.session_state["last_explanation"] = _request_json(
                "POST",
                "/predictions/explain",
                params={"top_k": 10},
                payload=request_payload,
            )
        except ApiError as error:
            st.error(str(error))

    prediction = st.session_state.get("last_prediction")
    if prediction and (
        prediction["case_id"] == selected_case_id
        and prediction["prefix_length"] == prefix_length
    ):
        st.metric(
            "Predicted remaining time",
            f"{prediction['remaining_time_days']:,.1f} days",
            help=(
                f"{prediction['remaining_time_hours']:,.1f} hours as of "
                f"{prediction['as_of']}"
            ),
        )
        st.caption(f"Model: {prediction['model_name']}")

    explanation = st.session_state.get("last_explanation")
    if explanation and (
        explanation["case_id"] == selected_case_id
        and explanation["prefix_length"] == prefix_length
    ):
        st.subheader("Prediction explanation")
        st.caption(
            "SHAP values add up to the model output on the "
            "log1p(hours) scale; positive values increase that output."
        )
        contributions = pd.DataFrame(explanation["contributions"])
        if not contributions.empty:
            contributions = contributions.sort_values("shap_value")
            chart = px.bar(
                contributions,
                x="shap_value",
                y="feature",
                orientation="h",
                color="direction",
                color_discrete_map={
                    "increases log1p prediction": "#c95b49",
                    "decreases log1p prediction": "#167d83",
                    "no contribution": "#8c98a4",
                },
                hover_data=["feature_value"],
                labels={
                    "shap_value": "SHAP value (log1p hours)",
                    "feature": "Feature",
                    "direction": "Effect",
                    "feature_value": "Observed feature value",
                },
            )
            chart.update_layout(
                height=460,
                margin=dict(l=10, r=10, t=20, b=10),
                yaxis_title=None,
                legend_title_text="",
            )
            st.plotly_chart(chart, width="stretch")
        st.caption(
            f"Prediction: {explanation['remaining_time_days']:,.1f} days · "
            f"explained output: "
            f"{explanation['predicted_log1p_hours']:.3f}"
        )

    with st.expander("Observed case events"):
        try:
            case_detail = _get_json(f"/cases/{selected_case_id}")
        except ApiError as error:
            st.error(str(error))
        else:
            st.dataframe(
                pd.DataFrame(case_detail["events"]),
                hide_index=True,
                width="stretch",
            )


def _render_model_performance() -> None:
    st.title("Model performance & limitations")
    st.write(
        "Validation results are shown separately from test-set results. "
        "No fresh test score is presented here."
    )

    try:
        performance = _get_json("/model/performance")
    except ApiError as error:
        _show_api_error(error)

    validation = performance["validation_metrics"]
    metrics = st.columns(3)
    metrics[0].metric(
        "Validation MAE",
        f"{validation['mae_hours']:,.1f} h",
        f"{validation['mae_hours'] / 24:,.2f} days",
    )
    metrics[1].metric(
        "Validation RMSE",
        f"{validation['rmse_hours']:,.1f} h",
    )
    metrics[2].metric("Validation R²", f"{validation['r2']:.3f}")

    st.caption(
        f"Model: {performance['model_name']} · selected by "
        f"{performance['selection_metric']} · final fit uses "
        f"{performance['final_training_rows']:,} train+validation rows "
        f"across {performance['final_training_cases']:,} cases."
    )

    st.subheader("Validation-only baselines")
    baselines = pd.DataFrame(performance["baselines"])
    if not baselines.empty:
        baselines["validation_mae_days"] = (
            baselines["validation_mae_hours"] / 24
        )
        st.dataframe(
            baselines,
            hide_index=True,
            width="stretch",
            column_config={
                "model": "Baseline",
                "validation_mae_hours": st.column_config.NumberColumn(
                    "MAE (hours)",
                    format="%.1f",
                ),
                "validation_mae_days": st.column_config.NumberColumn(
                    "MAE (days)",
                    format="%.2f",
                ),
            },
        )

    candidates = pd.DataFrame(performance["validation_candidates"])
    if not candidates.empty:
        st.subheader("Candidate comparison on validation")
        st.dataframe(
            candidates,
            hide_index=True,
            width="stretch",
            column_config={
                "model": "Candidate",
                "features": st.column_config.NumberColumn(
                    "Features",
                    format="%d",
                ),
                "validation_mae_hours": st.column_config.NumberColumn(
                    "MAE (hours)",
                    format="%.1f",
                ),
                "validation_rmse_hours": st.column_config.NumberColumn(
                    "RMSE (hours)",
                    format="%.1f",
                ),
                "validation_r2": st.column_config.NumberColumn(
                    "R²",
                    format="%.3f",
                ),
            },
        )

    st.subheader("Limitations")
    for limitation in performance["limitations"]:
        st.warning(limitation)


def main() -> None:
    st.set_page_config(
        page_title="ProcessMind AI",
        page_icon="P",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        .block-container {padding-top: 2rem; padding-bottom: 3rem;}
        [data-testid="stMetric"] {
            background: linear-gradient(135deg, #f3f8f8, #ffffff);
            border: 1px solid #e0ebeb;
            padding: 1rem;
            border-radius: 0.8rem;
        }
        [data-testid="stMetricLabel"],
        [data-testid="stMetricValue"],
        [data-testid="stMetricDelta"] {
            color: #183a3a;
        }
        [data-testid="stSidebar"] {
            border-right: 1px solid #e5eeee;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.sidebar.title("ProcessMind AI")
    st.sidebar.caption("Predictive business process intelligence")
    page = st.sidebar.radio(
        "Navigate",
        [
            "Overview",
            "Process map & bottlenecks",
            "Case prediction",
            "Model performance & limitations",
        ],
    )
    st.sidebar.divider()
    st.sidebar.caption(f"API: {API_BASE_URL}")

    if page == "Overview":
        _render_overview()
    elif page == "Process map & bottlenecks":
        _render_process()
    elif page == "Case prediction":
        _render_case_prediction()
    else:
        _render_model_performance()


if __name__ == "__main__":
    main()
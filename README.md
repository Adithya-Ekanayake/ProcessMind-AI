# ProcessMind AI

**Predictive Business Process Intelligence**

ProcessMind AI is an event-log analytics project exploring how process mining and
machine learning can help understand and predict business process behavior. The
project uses the BPI Challenge 2017 event log for its analysis; the dataset itself
is not included in this repository.

## Project status

Completed groundwork includes event-log inspection and cleaning, case duration
and outcome analysis, prefix and process feature engineering, remaining-time
target calculation, modeling dataset preparation, and an initial prediction
leakage audit.

Predictive model training, evaluation, explainability, anomaly detection, and
the application interface are planned development steps.

## Technology

- Python
- PM4Py for process mining
- pandas and NumPy for data preparation
- scikit-learn and XGBoost for machine learning
- SHAP for model explainability
- Streamlit and FastAPI for planned application interfaces

See [requirements.txt](requirements.txt) for the current Python dependencies.

## Getting started

Create and activate a virtual environment in PowerShell, then install the
dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Obtain the BPI Challenge 2017 event log from its authorized source and place it
at `data/raw/BPI Challenge 2017.xes`. Raw event logs, processed datasets, model
artifacts, and local environment files are excluded from Git; they must be
created or supplied locally.

## Repository structure

```text
data/                      Local event logs and generated datasets (not tracked)
src/data_processing/       Event-log inspection and cleaning
src/feature_engineering/   Case, prefix, and process feature preparation
src/process_mining/        Process-mining components
src/models/                Model-related components
src/evaluation/            Evaluation components
```

Streamlit and API interfaces are planned; model training and evaluation are
also still in progress.

## Data and privacy

This repository contains project code and documentation, not the BPI event log
or generated data. Do not commit private credentials, local environment files,
or data/model artifacts.
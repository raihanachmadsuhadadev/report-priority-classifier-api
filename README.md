# Report Priority Classifier API

## Overview

Report Priority Classifier API is an Intermediate AI/ML Mini Project that integrates a trained scikit-learn text classifier with a Flask REST API. Training and model serving have separate, explicit lifecycles.

## Problem Statement

The model classifies synthetic Indonesian report text into `low`, `medium`, or `high` priority for an automated-triage demonstration. It is not an official decision system.

## Dataset

`data/reports.csv` contains 180 synthetic Indonesian reports with 60 examples per label. It contains no personal information, missing values, or duplicate rows and is not sourced from actual public complaints.

## Priority Labels

- `low`: minor maintenance with limited impact and no urgency.
- `medium`: disruption requiring relatively prompt attention without an immediate emergency.
- `high`: potential danger, serious service disruption, blocked access, or an urgent condition.

## Machine Learning Workflow

```text
reports.csv -> train.py -> Stratified Train/Test Split -> TF-IDF
            -> Logistic Regression -> Evaluation -> joblib Pipeline
            -> Flask API -> POST /api/predict
```

## Model

Text is represented using TF-IDF unigrams and bigrams. Logistic Regression is used because it is a practical baseline for sparse TF-IDF features, supports multiclass classification, and provides `predict_proba` for confidence values.

## Training

```powershell
python train.py
```

Training is separate from serving. The API never trains or retrains the model.

## Evaluation

Latest verified held-out results:

| Metric | Value |
| --- | ---: |
| Accuracy | 1.0000 |
| Precision Weighted | 1.0000 |
| Recall Weighted | 1.0000 |
| F1 Weighted | 1.0000 |

These results reflect a small, structured synthetic dataset and should not be interpreted as real-world performance.

## Model Persistence

`artifacts/report_priority_pipeline.joblib` contains the complete fitted TF-IDF and Logistic Regression pipeline. The Flask application loads this trusted local artifact once during startup. Joblib/pickle-like artifacts should only be loaded from trusted sources.

## API Architecture

```text
run.py -> create_app() -> ReportClassifier -> loaded joblib pipeline -> routes
```

The classifier is stored in `app.extensions["report_classifier"]` and reused across requests.

## Endpoints

- `GET /api/health`
- `POST /api/predict`

## Health Example

`GET /api/health`

```json
{
  "status": "ok",
  "service": "Report Priority Classifier API",
  "model_loaded": true
}
```

## Prediction Request

`POST /api/predict`

```json
{
  "report_text": "Kabel listrik terputus dan menjuntai di jalan sehingga membahayakan pengendara."
}
```

## Prediction Response

Actual response from the latest verified runtime smoke test:

```json
{
  "priority": "high",
  "confidence": 0.7194,
  "message": "Report classified successfully."
}
```

## Validation

Requests must use JSON with exactly one `report_text` field. The value is required, must be a string, must remain non-empty after trimming, and may contain at most 1000 characters. Unknown fields are rejected. Errors, including 404 and 405 responses, use JSON.

## Confidence

Confidence is the predicted class probability returned by `predict_proba`, rounded to four decimal places. It is not a guarantee of correctness.

## Project Structure

```text
report-priority-classifier-api/
├── app/
│   ├── __init__.py
│   ├── routes.py
│   ├── classifier.py
│   └── errors.py
├── data/
│   └── reports.csv
├── artifacts/
│   ├── report_priority_pipeline.joblib
│   └── metrics.json
├── tests/
│   ├── conftest.py
│   ├── test_api.py
│   └── test_training.py
├── screenshots/
│   └── .gitkeep
├── train.py
├── run.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Testing

```powershell
pytest -q
```

The latest verified run passed 19 tests.

## Getting Started

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python train.py
python run.py
```

The API is then available at `http://127.0.0.1:5000`. If that port is unavailable:

```powershell
$env:PORT=5055
python run.py
```

## Screenshots

### Health Check

![Health Check](./screenshots/health-check.png)

### Priority Prediction

![Priority Prediction](./screenshots/high-priority-prediction.png)

### Validation Error

![Validation Error](./screenshots/prediction-validation.png)

No synthetic screenshots are included; these paths are prepared for manual Insomnia captures.

## Limitations

- Synthetic, small, and deliberately structured dataset
- Simple TF-IDF representation and one baseline classifier
- No real-world probability calibration or monitoring
- Classification can be wrong
- Not intended for automated high-stakes or public-service decisions

## Project Scope

The Mini Project intentionally excludes authentication, databases, frontend work, advanced NLP, multiple models, deployment, monitoring, batch prediction, and retraining endpoints.

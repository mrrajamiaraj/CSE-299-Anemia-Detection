# CBC anemia classifier

[![CI](https://github.com/mrrajamiaraj/CSE-299-Anemia-Detection/actions/workflows/ci.yml/badge.svg)](https://github.com/mrrajamiaraj/CSE-299-Anemia-Detection/actions/workflows/ci.yml)

A web app that sorts a Complete Blood Count (CBC) into one of nine categories: healthy, five kinds of anemia, low platelets, and two leukemia patterns. A saved Random Forest makes the prediction, FastAPI serves it, and a plain HTML, CSS and JavaScript page collects the 14 values.

> **This is a student project, not a medical device.** It has not been clinically validated. Do not use it to diagnose or treat anyone.

![The form filled with a low-haemoglobin result, and the prediction table below it](docs/screenshot.png)

## How it works

```mermaid
flowchart LR
    A[Browser form<br/>14 CBC values] -->|POST /predict| B[FastAPI<br/>checks units and ranges]
    B --> C[Median imputer]
    C --> D[Random Forest<br/>400 trees]
    D --> E[Class shares<br/>for 9 categories]
    E -->|JSON| A
```

| Part | Where | What it does |
|---|---|---|
| API | `backend/main.py` | Validates input, runs the model, returns every class with its share |
| Model | `backend/rf_blood_model.joblib` | scikit-learn pipeline: `SimpleImputer(median)` then `RandomForestClassifier(n_estimators=400, class_weight="balanced", random_state=42)` |
| Metadata | `backend/rf_metadata.json` | Feature order, class names and the recorded test scores |
| Page | `frontend/` | Form, error messages and results table; no build step |

## Run it

You need Python 3.11 or 3.12.

```bash
git clone https://github.com/mrrajamiaraj/CSE-299-Anemia-Detection.git
cd CSE-299-Anemia-Detection/backend
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --port 8000
```

In a second terminal, from the repository root:

```bash
python -m http.server 5500 -d frontend
```

Open <http://127.0.0.1:5500>. On your own machine the page calls the local API; interactive API docs are at <http://127.0.0.1:8000/docs>.

**Keep the pinned scikit-learn version.** The model was saved with 1.5.1. Versions 1.6 and 1.7 load it but fail on every prediction, and 1.10 cannot open it.

## API

`POST /predict` takes all 14 values. White cells, lymphocyte and neutrophil counts, and platelets are in **10³/µL**, so a platelet count of 250,000 is entered as `250`.

```bash
curl -X POST http://127.0.0.1:8000/predict -H 'Content-Type: application/json' -d '{
  "WBC": 7.0, "LYMp": 30, "NEUTp": 62, "LYMn": 2.1, "NEUTn": 4.3, "RBC": 3.9, "HGB": 8.5,
  "HCT": 28, "MCV": 68, "MCH": 21, "MCHC": 29, "PLT": 350, "PDW": 14, "PCT": 0.3
}'
```

The reply names the top class and gives the share for all nine:

```json
{ "predicted_class": "Iron deficiency anemia", "probabilities": { "Iron deficiency anemia": 0.945, "...": 0.0 } }
```

Negative, missing, non-numeric or impossibly large values get a `422` that names the field. `GET /health` lists the features and classes.

| Variable | Default | Purpose |
|---|---|---|
| `ALLOWED_ORIGINS` | `*` | Comma-separated sites that may call the API |
| `MODEL_PATH`, `LE_PATH`, `META_PATH` | files in `backend/` | Use a different model |

## Model results

`rf_metadata.json` records these scores from the original held-out test split:

| Metric | Score |
|---|---|
| Accuracy | 98.4% |
| Macro F1 | 0.946 |

Read them with care:

- **They can't be reproduced from this repository.** The training notebook and dataset are not included.
- **The training data had outliers.** Some of the trees split on impossible values, such as a neutrophil percentage above 2,700.
- **The diagnoses may follow fixed rules.** Anemia types are largely defined by the same values the model sees, so high accuracy does not show that it finds anything a rule table would miss.
- **There is no external validation** on patients from another hospital or laboratory.

## Tests

```bash
pip install -r backend/requirements-dev.txt
python -m pytest backend/tests
```

They check that the metadata matches the saved model, that three textbook patterns get the expected label, and that wrong units and impossible values are refused. CI runs them on every pull request.

## Next steps

- Publish the training notebook with a data source and licence, so the scores can be checked.
- Clean the outliers, retrain, and compare against a simple rule-based baseline.
- Show which values drove each prediction.

## Author

Maintained by [Md. Raja Mia Raj](https://github.com/mrrajamiaraj). Built for CSE 299 at North South University.

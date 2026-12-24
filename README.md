# Diabetes Prediction with Machine Learning

> Educational ML demonstration comparing Logistic Regression and Random Forest through a FastAPI + React application.

## Overview

The application accepts eight numeric features from the Pima Indians Diabetes dataset and returns predictions from two trained scikit-learn classifiers.

This repository is intended for **learning and model-comparison purposes**. It is not a medical device, diagnostic system, or clinically validated prediction service.

## Dataset

The model code expects the **Pima Indians Diabetes** dataset with 768 rows, 8 predictor variables, and a binary outcome.

At startup, the backend downloads the CSV from a GitHub-hosted copy of the dataset:

```text
https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv
```

No local database is required for the training data, but backend startup therefore depends on access to that URL.

### Input features

1. Pregnancies
2. Glucose
3. Blood Pressure
4. Skin Thickness
5. Insulin
6. BMI
7. Diabetes Pedigree Function
8. Age

## Models

### Logistic Regression

Used as the simpler, interpretable baseline. Features are standardized with `StandardScaler` fitted only on the training split.

### Random Forest

Used as the tree-based comparison model with 100 estimators and a fixed random seed.

## Reported evaluation

Both models use the same **stratified 80/20 split** with `random_state=42`. The table shows previously reported results from one run. For the models trained on your machine, open [the metrics endpoint](http://localhost:8001/api/models/metrics) after startup.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7143 | 0.6087 | 0.5185 | 0.5600 | 0.8230 |
| Random Forest | 0.7597 | 0.6809 | 0.5926 | 0.6337 | 0.8147 |

These are demonstration metrics for that single split. They should not be treated as a general estimate of clinical performance.

The current preprocessing does not perform clinical missing-value imputation or external validation, and the dataset's zero-valued measurements are used as numeric inputs.

## API

Backend endpoints:

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/` | API root response |
| GET | `/api/models/metrics` | Return stored holdout metrics |
| POST | `/api/predict` | Run both models on validated input |

Example request:

```json
{
  "pregnancies": 6,
  "glucose": 148,
  "blood_pressure": 72,
  "skin_thickness": 35,
  "insulin": 0,
  "bmi": 33.6,
  "diabetes_pedigree_function": 0.627,
  "age": 50
}
```

The API checks the range of each input and rejects booleans and non-finite values. It returns a class prediction and probabilities from each model. Use sample values for this educational demo and keep personal health data out of requests.

## Frontend

The frontend is a React application built with the repository's CRA/CRACO toolchain. It displays model metrics, collects feature values, and calls the FastAPI backend. Editing any input cancels in-flight prediction requests and clears prior results so displayed predictions always match the current form values.

## Run locally

### Backend

Start from the repository root with Python 3.11, the version used in CI. The first request can be served once both models have finished training.

```bash
cd backend
python -m pip install -r requirements.txt
python -m uvicorn server:app --host 127.0.0.1 --port 8001 --reload
```

### Frontend

Open a second terminal at the repository root with Node.js 20, the version used in CI. The [frontend](frontend/package.json) uses npm (`package-lock.json`) and CRACO.

```bash
cd frontend
npm ci
npm start
```

By default:

- Frontend: `http://localhost:3000`
- Backend: `http://localhost:8001`
- API docs: `http://localhost:8001/docs`

The backend's CORS configuration defaults to `http://localhost:3000` (with credentials disabled) and can be overridden with `CORS_ORIGINS`. The frontend's `REACT_APP_BACKEND_URL` defaults to `http://localhost:8001`.

## Validation and testing

### Backend tests

Offline backend tests in `backend/test_validation.py` cover input bounds, non-finite and boolean rejection, mocked dataset training/metrics/prediction endpoints, atomic model reload behavior, error handling, and CORS headers without requiring network access. GitHub Actions runs these checks on every push and pull request.

Run the same tests from the repository root after installing the backend dependencies.

```bash
cd backend
python -m pytest -q test_validation.py
```

The tests use a small simulated dataset. They check the API and training code without reproducing the evaluation scores above.

### Frontend tests

Frontend regression tests in `frontend/src/App.test.js` (using the `@/` Jest path mapping in `frontend/craco.config.js`) mock `axios` to verify that editing inputs, resetting the form, starting a newer request, or unmounting aborts in-flight predictions, ignores late responses/errors, and clears stale displayed results. GitHub Actions runs `npm ci`, the frontend test suite, and a production build on every push and pull request.

```bash
cd frontend
CI=true npm test -- --watchAll=false
npm run build
```

## Project structure

```text
Diabetes-Prediction-ML/
├── backend/
├── frontend/
├── .github/
├── LICENSE
└── README.md
```

## License

See [LICENSE](LICENSE).

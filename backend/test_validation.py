import importlib
import io
import warnings
from unittest.mock import patch

from fastapi.testclient import TestClient
from pydantic import ValidationError
import pytest

import server
from server import PredictionInput, load_and_train_models, parse_cors_origins

SAMPLE_PAYLOAD = {
    "pregnancies": 6,
    "glucose": 148,
    "blood_pressure": 72,
    "skin_thickness": 35,
    "insulin": 0,
    "bmi": 33.6,
    "diabetes_pedigree_function": 0.627,
    "age": 50,
}


def _make_synthetic_csv() -> bytes:
    """Build a small, deterministic Pima-like CSV with both outcome classes."""
    rows = []
    for i in range(20):
        outcome = 1 if i >= 10 else 0
        offset = 40 if outcome == 1 else 0
        rows.append(
            ",".join(
                str(val)
                for val in [
                    i % 8,
                    90 + offset + i,
                    65 + (i % 10),
                    20 + (i % 12),
                    50 + offset * 2 + i,
                    22.0 + outcome * 10.0 + (i % 5),
                    round(0.2 + outcome * 0.5 + (i % 4) * 0.05, 3),
                    25 + outcome * 20 + i,
                    outcome,
                ]
            )
        )
    return ("\n".join(rows) + "\n").encode("utf-8")


class _FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()


@pytest.fixture
def isolated_model_state(monkeypatch):
    monkeypatch.setattr(server, "models", {})
    monkeypatch.setattr(server, "scaler", None)
    monkeypatch.setattr(server, "metrics", {})


def test_valid_prediction_input():
    value = PredictionInput(**SAMPLE_PAYLOAD)
    assert value.glucose == 148


@pytest.mark.parametrize(
    "payload",
    [
        {
            "pregnancies": 0,
            "glucose": 0,
            "blood_pressure": 0,
            "skin_thickness": 0,
            "insulin": 0,
            "bmi": 0,
            "diabetes_pedigree_function": 0,
            "age": 0,
        },
        {
            "pregnancies": 20,
            "glucose": 300,
            "blood_pressure": 200,
            "skin_thickness": 100,
            "insulin": 1000,
            "bmi": 80,
            "diabetes_pedigree_function": 5,
            "age": 120,
        },
    ],
)
def test_boundary_prediction_inputs_are_accepted(payload):
    PredictionInput(**payload)


@pytest.mark.parametrize(
    "field,value",
    [
        ("pregnancies", -1),
        ("pregnancies", 21),
        ("glucose", -0.1),
        ("glucose", 301),
        ("blood_pressure", -1),
        ("blood_pressure", 201),
        ("skin_thickness", -1),
        ("skin_thickness", 101),
        ("insulin", -1),
        ("insulin", 1001),
        ("bmi", -1),
        ("bmi", 81),
        ("diabetes_pedigree_function", -0.1),
        ("diabetes_pedigree_function", 5.1),
        ("age", -1),
        ("age", 130),
    ],
)
def test_out_of_range_values_are_rejected(field, value):
    payload = {**SAMPLE_PAYLOAD, field: value}
    with pytest.raises(ValidationError):
        PredictionInput(**payload)


@pytest.mark.parametrize(
    "bad_value",
    [float("nan"), float("inf"), float("-inf"), True, False],
)
def test_non_finite_and_boolean_values_are_rejected(bad_value):
    payload = {**SAMPLE_PAYLOAD, "glucose": bad_value}
    with pytest.raises(ValidationError):
        PredictionInput(**payload)


def test_root_endpoint():
    client = TestClient(server.app)
    response = client.get("/api/")
    assert response.status_code == 200
    assert response.json() == {"message": "Diabetes Prediction API"}


def test_endpoints_return_503_when_models_not_loaded(isolated_model_state):
    client = TestClient(server.app)
    assert client.get("/api/models/metrics").status_code == 503
    assert client.post("/api/predict", json=SAMPLE_PAYLOAD).status_code == 503


def test_train_metrics_and_predict_without_feature_name_warning(isolated_model_state):
    csv_bytes = _make_synthetic_csv()
    with patch(
        "server.urllib.request.urlopen",
        return_value=_FakeResponse(csv_bytes),
    ):
        load_and_train_models()

    client = TestClient(server.app)

    metrics_resp = client.get("/api/models/metrics")
    assert metrics_resp.status_code == 200
    metrics_data = metrics_resp.json()
    for model_name in ("logistic_regression", "random_forest"):
        assert model_name in metrics_data
        for metric_name in ("accuracy", "precision", "recall", "f1_score", "roc_auc"):
            assert 0.0 <= metrics_data[model_name][metric_name] <= 1.0

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pred_resp = client.post("/api/predict", json=SAMPLE_PAYLOAD)

    assert pred_resp.status_code == 200
    assert not [
        w for w in caught if "does not have valid feature names" in str(w.message)
    ]

    pred_data = pred_resp.json()
    for model_name in ("logistic_regression", "random_forest"):
        entry = pred_data[model_name]
        assert entry["prediction"] in (0, 1)
        assert entry["result"] == (
            "Diabetic" if entry["prediction"] == 1 else "Not Diabetic"
        )
        assert 0.0 <= entry["probability_no_diabetes"] <= 1.0
        assert 0.0 <= entry["probability_diabetes"] <= 1.0
        assert entry["probability_no_diabetes"] + entry["probability_diabetes"] == pytest.approx(
            1.0, abs=1e-3
        )


def test_invalid_api_payload_returns_422(isolated_model_state):
    client = TestClient(server.app)
    response = client.post("/api/predict", json={"pregnancies": 6, "glucose": 148})
    assert response.status_code == 422


def test_load_and_train_models_is_atomic_on_bad_data(isolated_model_state):
    sentinel_models = {"existing": True}
    sentinel_metrics = {"existing": True}
    server.models = sentinel_models
    server.scaler = object()
    server.metrics = sentinel_metrics

    with patch(
        "server.urllib.request.urlopen",
        return_value=_FakeResponse(b"1,2,3,4,5,6,7,8,\n"),
    ):
        with pytest.raises(ValueError):
            load_and_train_models()

    assert server.models is sentinel_models
    assert server.metrics is sentinel_metrics


def test_predict_error_does_not_leak_internal_details(isolated_model_state):
    class _BrokenScaler:
        def transform(self, _data):
            raise RuntimeError("sensitive internal detail")

    server.models = {"logistic_regression": object(), "random_forest": object()}
    server.scaler = _BrokenScaler()

    client = TestClient(server.app)
    response = client.post("/api/predict", json=SAMPLE_PAYLOAD)
    assert response.status_code == 500
    assert response.json() == {"detail": "Prediction failed."}


def test_parse_cors_origins():
    assert parse_cors_origins("") == ["http://localhost:3000"]
    assert parse_cors_origins(" https://a.example , https://b.example ") == [
        "https://a.example",
        "https://b.example",
    ]
    assert parse_cors_origins("http://localhost:3000, *") == ["*"]


def test_wildcard_cors_never_allows_credentials(monkeypatch):
    monkeypatch.setenv("CORS_ORIGINS", "*")
    try:
        reloaded = importlib.reload(server)
        client = TestClient(reloaded.app)
        response = client.get("/api/", headers={"Origin": "https://evil.example"})
        assert response.status_code == 200
        assert response.headers.get("access-control-allow-credentials") is None
        assert response.headers.get("access-control-allow-origin") == "*"
    finally:
        monkeypatch.delenv("CORS_ORIGINS", raising=False)
        importlib.reload(server)

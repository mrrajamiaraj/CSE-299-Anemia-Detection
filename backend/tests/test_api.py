import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import main

client = TestClient(main.app)

TYPICAL = {
    "WBC": 7.0, "LYMp": 30, "NEUTp": 62, "LYMn": 2.1, "NEUTn": 4.3, "RBC": 4.9, "HGB": 14.5,
    "HCT": 43, "MCV": 88, "MCH": 29.5, "MCHC": 33.5, "PLT": 250, "PDW": 14, "PCT": 0.25,
}


def predict(**changes):
    return client.post("/predict", json={**TYPICAL, **changes})


def test_health_lists_the_features_and_classes():
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert len(body["features"]) == 14
    assert len(body["classes"]) == 9


def test_metadata_agrees_with_the_saved_model():
    meta = json.loads((Path(main.__file__).parent / "rf_metadata.json").read_text())
    assert meta["features"] == list(main.model.feature_names_in_)
    assert meta["classes"] == list(main.label_encoder.classes_)
    assert set(meta["features"]) == set(main.CBCInput.model_fields)


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({}, "Healthy"),
        (
            {"RBC": 3.9, "HGB": 8.5, "HCT": 28, "MCV": 68, "MCH": 21, "MCHC": 29, "PLT": 350, "PCT": 0.3},
            "Iron deficiency anemia",
        ),
        ({"PLT": 40, "PCT": 0.05}, "Thrombocytopenia"),
    ],
)
def test_textbook_patterns_get_the_expected_label(changes, expected):
    response = predict(**changes)
    assert response.status_code == 200
    body = response.json()
    assert body["predicted_class"] == expected
    assert body["probabilities"][expected] == max(body["probabilities"].values())
    assert sum(body["probabilities"].values()) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "changes",
    [
        {"HGB": -1},
        {"LYMp": 130},
        {"WBC": 7000},  # cells/uL instead of 10^3/uL
        {"PLT": 250000},
        {"HGB": "abc"},
        {"HGB": None},
        {"UNKNOWN": 1},
    ],
)
def test_impossible_or_wrong_unit_values_are_rejected(changes):
    assert predict(**changes).status_code == 422


def test_missing_field_is_rejected():
    payload = {k: v for k, v in TYPICAL.items() if k != "MCV"}
    assert client.post("/predict", json=payload).status_code == 422


def test_model_failure_is_a_server_error_without_internals(monkeypatch):
    class Broken:
        def predict_proba(self, _):
            raise ValueError("secret internals")

    monkeypatch.setattr(main, "model", Broken())
    response = predict()
    assert response.status_code == 500
    assert "secret internals" not in response.text

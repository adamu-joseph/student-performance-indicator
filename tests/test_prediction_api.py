"""Tests for the FastAPI prediction application."""

from typing import Any
from unittest.mock import Mock

from fastapi.testclient import TestClient

import App as prediction_app


class FakePredictionPipeline:
    is_ready = True

    def initialize_artifacts(self) -> None:
        self.initialized = True

    def predict_student_performance(
        self, student_data: dict[str, Any], request_id: str
    ) -> dict[str, Any]:
        self.student_data = student_data
        return {
            "prediction_id": request_id,
            "status": "success",
            "predicted_grade": 85.5,
            "model": {"name": "FakeModel", "version": "abc123def456"},
        }


def valid_request() -> dict[str, Any]:
    return {
        "Hours_Studied": 20,
        "Attendance": 90,
        "Sleep_Hours": 7,
        "Previous_Scores": 80,
        "Tutoring_Sessions": 2,
        "Physical_Activity": 3,
        "Parental_Involvement": "High",
        "Access_to_Resources": "Medium",
        "Extracurricular_Activities": "Yes",
        "Motivation_Level": "High",
        "Internet_Access": "Yes",
        "Family_Income": "Medium",
        "Teacher_Quality": "High",
        "School_Type": "Public",
        "Peer_Influence": "Positive",
        "Learning_Disabilities": "No",
        "Parental_Education_Level": "College",
        "Distance_from_Home": "Near",
        "Gender": "Female",
    }


def test_prediction_api_returns_prediction_and_request_id(
    monkeypatch: Any,
) -> None:
    fake_pipeline = FakePredictionPipeline()
    monkeypatch.setattr(
        prediction_app, "PredictionPipeline", lambda **kwargs: fake_pipeline
    )

    with TestClient(prediction_app.app) as client:
        health = client.get("/health")
        response = client.post("/predict", json=valid_request())

    assert health.status_code == 200
    assert health.json() == {"status": "ready"}
    assert response.status_code == 200
    assert response.json()["prediction_id"] == response.headers["X-Request-ID"]
    assert response.json()["predicted_grade"] == 85.5
    assert response.json()["model"]["name"] == "FakeModel"
    assert response.headers["X-Request-ID"]


def test_prediction_api_rejects_invalid_input_without_echoing_student_data(
    monkeypatch: Any,
) -> None:
    fake_pipeline = FakePredictionPipeline()
    monkeypatch.setattr(
        prediction_app, "PredictionPipeline", lambda **kwargs: fake_pipeline
    )
    logger_warning = Mock()
    monkeypatch.setattr(prediction_app.logger, "warning", logger_warning)
    student = valid_request()
    student["Attendance"] = 101

    with TestClient(prediction_app.app) as client:
        response = client.post("/predict", json=student)
        invalid_type = valid_request()
        invalid_type["Attendance"] = "not-a-number"
        type_response = client.post("/predict", json=invalid_type)

    assert response.status_code == 422
    assert response.json()["detail"] == "Invalid prediction request"
    assert "student" not in response.text.lower()
    assert response.headers["X-Request-ID"]
    assert type_response.status_code == 422
    logger_warning.assert_called()

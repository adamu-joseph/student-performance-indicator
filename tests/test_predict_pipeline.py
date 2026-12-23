"""Tests for the trained-model prediction pipeline."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import student_perform.pipeline.predict_pipeline as prediction_module
from student_perform.pipeline.predict_pipeline import (
    PredictConfig,
    PredictionInputError,
    PredictionPipeline,
    PredictionServiceNotReadyError,
)
from student_perform.utils.logger import get_logger

EXPECTED_FEATURES = (
    "Hours_Studied",
    "Attendance",
    "Sleep_Hours",
    "Previous_Scores",
    "Tutoring_Sessions",
    "Physical_Activity",
    "Parental_Involvement",
    "Access_to_Resources",
    "Extracurricular_Activities",
    "Motivation_Level",
    "Internet_Access",
    "Family_Income",
    "Teacher_Quality",
    "School_Type",
    "Peer_Influence",
    "Learning_Disabilities",
    "Parental_Education_Level",
    "Distance_from_Home",
    "Gender",
)


class FakePreprocessor:
    def __init__(
        self,
        feature_names: tuple[str, ...] = EXPECTED_FEATURES,
        output_feature_names: tuple[str, ...] = ("feature_1", "feature_2"),
    ) -> None:
        self.feature_names_in_ = np.asarray(feature_names)
        self.output_feature_names = output_feature_names
        self.transformers_: list[tuple[str, Any, list[str]]] = []
        self.transformed_input: pd.DataFrame | None = None

    def get_feature_names_out(self) -> np.ndarray:
        return np.asarray(self.output_feature_names)

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        self.transformed_input = frame
        return np.asarray([[1.0, 2.0]])


class FakeModel:
    n_features_in_ = 2

    def __init__(self, prediction: float = 85.5) -> None:
        self.prediction = prediction
        self.predicted_input: np.ndarray | None = None

    def predict(self, features: np.ndarray) -> np.ndarray:
        self.predicted_input = features
        return np.asarray([self.prediction])


def valid_student() -> dict[str, Any]:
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


def test_prediction_config_uses_data_validation_schema_and_ranges(
    tmp_path: Path,
) -> None:
    validation_config_path = tmp_path / "data_validation_config.yaml"
    validation_config_path.write_text(
        """\
config:
  output_dir: artifacts/reports/validation
schema:
  target_column: Exam_Score
  numeric_columns: [Study_Hours]
  categorical_columns: [Study_Mode]
  expected_categories:
    Study_Mode: [A, B]
thresholds:
  max_missing_pct: 2.0
  min_row_count: 1
  numeric_ranges:
    Study_Hours: [1, 10]
    Exam_Score: [0, 100]
""",
        encoding="utf-8",
    )
    prediction_config_path = tmp_path / "prediction_config.yaml"
    prediction_config_path.write_text(
        "use_numeric_bounds: true\n",
        encoding="utf-8",
    )

    config = PredictConfig.from_yaml(
        get_logger(),
        prediction_config_path,
        validation_config_path,
    )

    assert config.expected_features == ("Study_Hours", "Study_Mode")
    assert config.numeric_bounds == {"Study_Hours": (1.0, 10.0)}
    assert config.use_numeric_bounds is True


def prepare_pipeline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    model: FakeModel | None = None,
    preprocessor: FakePreprocessor | None = None,
) -> PredictionPipeline:
    artifact_dir = tmp_path / "models"
    artifact_dir.mkdir()
    (artifact_dir / "model.pkl").write_bytes(b"fake model")
    (artifact_dir / "preprocessor.pkl").write_bytes(b"fake preprocessor")

    loaded_model = model or FakeModel()
    loaded_preprocessor = preprocessor or FakePreprocessor()
    monkeypatch.setattr(
        prediction_module,
        "load_object",
        lambda path: (
            loaded_model if Path(path).name == "model.pkl" else loaded_preprocessor
        ),
    )
    config = PredictConfig(
        expected_features=EXPECTED_FEATURES,
        numeric_bounds={
            "Hours_Studied": (1.0, 44.0),
            "Attendance": (60.0, 100.0),
            "Sleep_Hours": (4.0, 10.0),
            "Previous_Scores": (50.0, 100.0),
            "Tutoring_Sessions": (0.0, 8.0),
            "Physical_Activity": (0.0, 6.0),
        },
        use_numeric_bounds=True,
    )
    pipeline = PredictionPipeline(get_logger(), config, artifact_dir)
    pipeline.initialize_artifacts()
    return pipeline


def test_initializes_compatible_artifacts_and_predicts_one_student(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = FakeModel()
    preprocessor = FakePreprocessor()
    pipeline = prepare_pipeline(tmp_path, monkeypatch, model, preprocessor)

    response = pipeline.predict_student_performance(valid_student(), "request-123")

    assert response["status"] == "success"
    assert response["predicted_grade"] == 85.5
    assert response["model"]["name"] == "FakeModel"
    assert len(response["model"]["version"]) == 12
    assert preprocessor.transformed_input is not None
    assert tuple(preprocessor.transformed_input.columns) == EXPECTED_FEATURES
    assert model.predicted_input is not None
    assert model.predicted_input.shape == (1, 2)


def test_creates_fitted_missing_indicator_columns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    names = (*EXPECTED_FEATURES, "Teacher_Quality_missing")
    preprocessor = FakePreprocessor(names)
    pipeline = prepare_pipeline(tmp_path, monkeypatch, preprocessor=preprocessor)
    student = valid_student()
    student["Teacher_Quality"] = None

    validated = pipeline.validate_prediction_input(student)

    assert validated.loc[0, "Teacher_Quality_missing"] == 1
    assert tuple(validated.columns) == names


def test_rejects_missing_fields_and_out_of_range_numeric_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pipeline = prepare_pipeline(tmp_path, monkeypatch)

    student = valid_student()
    student.pop("Gender")
    with pytest.raises(PredictionInputError, match="missing fields"):
        pipeline.validate_prediction_input(student)

    student = valid_student()
    student["Attendance"] = 101
    with pytest.raises(PredictionInputError, match="Attendance"):
        pipeline.validate_prediction_input(student)


def test_refuses_artifacts_with_incompatible_feature_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    preprocessor = FakePreprocessor(output_feature_names=("only_one",))
    config = PredictConfig(
        expected_features=EXPECTED_FEATURES,
        numeric_bounds={},
        use_numeric_bounds=False,
    )
    pipeline = PredictionPipeline(get_logger(), config, tmp_path)
    pipeline.artifact_dir.mkdir(exist_ok=True)
    (pipeline.artifact_dir / "model.pkl").write_bytes(b"fake model")
    (pipeline.artifact_dir / "preprocessor.pkl").write_bytes(b"fake preprocessor")
    monkeypatch.setattr(
        prediction_module,
        "load_object",
        lambda path: FakeModel() if Path(path).name == "model.pkl" else preprocessor,
    )

    with pytest.raises(
        PredictionServiceNotReadyError, match="feature counts are incompatible"
    ):
        pipeline.initialize_artifacts()

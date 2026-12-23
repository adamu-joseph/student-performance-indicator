"""Tests for saving trained model artifacts."""

from pathlib import Path
from typing import get_args, get_type_hints
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

import student_perform.steps.model_persistence_step as persistence
from student_perform.utils.utils import load_object


def test_saves_processed_dataset_and_model_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The step writes all artifacts and declares each returned output."""
    monkeypatch.setattr(persistence, "ARTIFACTS_PATH", tmp_path)
    log_info = Mock()
    monkeypatch.setattr(persistence.logger, "info", log_info)

    processed_path, model_path, preprocessor_path = (
        persistence.save_model_artifacts_step.entrypoint(
            feature_names=["feature_a", "feature_b"],
            x_train=np.array([[1.0, 2.0], [3.0, 4.0]]),
            x_test=np.array([[5.0, 6.0]]),
            y_train=np.array([10, 20]),
            y_test=np.array([30]),
            model={"kind": "model"},
            preprocessor={"kind": "preprocessor"},
        )
    )

    assert processed_path == tmp_path / "data" / "processed" / "processed_dataset.xlsx"
    assert model_path == tmp_path / "models" / "model.pkl"
    assert preprocessor_path == tmp_path / "models" / "preprocessor.pkl"
    assert processed_path.is_file()
    assert load_object(model_path) == {"kind": "model"}
    assert load_object(preprocessor_path) == {"kind": "preprocessor"}

    processed_df = pd.read_excel(processed_path)
    assert list(processed_df.columns) == ["feature_a", "feature_b", "Target"]
    assert processed_df["Target"].tolist() == [10, 20, 30]

    output_types = get_args(
        get_type_hints(
            persistence.save_model_artifacts_step.entrypoint,
            include_extras=True,
        )["return"]
    )
    assert len(output_types) == 3
    assert [output.__metadata__[0] for output in output_types] == [
        "processed_dataset_path",
        "model_path",
        "preprocessor_path",
    ]
    assert any(
        call.args[0] == "Model artifacts saved successfully"
        for call in log_info.call_args_list
    )


def test_skips_processed_dataset_when_feature_names_are_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The model artifacts still save when feature names cannot be extracted."""
    monkeypatch.setattr(persistence, "ARTIFACTS_PATH", tmp_path)
    log_warning = Mock()
    monkeypatch.setattr(persistence.logger, "warning", log_warning)

    processed_path, model_path, preprocessor_path = (
        persistence.save_model_artifacts_step.entrypoint(
            feature_names=[],
            x_train=np.array([[1.0]]),
            x_test=np.array([[2.0]]),
            y_train=np.array([10]),
            y_test=np.array([20]),
            model={"kind": "model"},
            preprocessor={"kind": "preprocessor"},
        )
    )

    assert processed_path is None
    assert model_path.is_file()
    assert preprocessor_path.is_file()
    log_warning.assert_called_once()


def test_logs_and_reraises_artifact_save_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Failures are logged with context and remain visible to the caller."""
    monkeypatch.setattr(persistence, "ARTIFACTS_PATH", tmp_path)
    log_error = Mock()
    monkeypatch.setattr(persistence.logger, "error", log_error)
    monkeypatch.setattr(
        persistence,
        "save_object",
        Mock(side_effect=OSError("disk unavailable")),
    )

    with pytest.raises(OSError, match="disk unavailable"):
        persistence.save_model_artifacts_step.entrypoint(
            feature_names=[],
            x_train=np.array([[1.0]]),
            x_test=np.array([[2.0]]),
            y_train=np.array([10]),
            y_test=np.array([20]),
            model={"kind": "model"},
            preprocessor={"kind": "preprocessor"},
        )

    log_error.assert_called_once()
    assert log_error.call_args.args[0] == "Failed to save model artifacts"
    assert log_error.call_args.kwargs["error"] == "disk unavailable"
    assert log_error.call_args.kwargs["exc_info"] is True

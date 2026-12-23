"""Tests for MLflow logging and model registration in the training step."""

from importlib import import_module
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from student_perform.components.model_trainer import ModelTrainingConfig

training_step_module = import_module("student_perform.steps.model_training_step")


class _FittedModel:
    def get_params(self, deep: bool = False) -> dict[str, bool]:
        _ = deep
        return {"positive": True}

    def predict(self, features: np.ndarray) -> np.ndarray:
        return np.zeros(len(features))


def test_training_logs_metrics_and_registers_selected_model(monkeypatch) -> None:
    config = ModelTrainingConfig(
        experiment_name="student_performance_prediction",
        random_state=42,
        cv_folds=5,
        n_jobs=1,
        use_random_search=False,
        n_iter=1,
        verbose=0,
        active_models=("linear_regression",),
        models_settings={},
        search_spaces={},
        metrics={},
        selection_criterion="r2_score",
        higher_is_better=True,
        min_improvement=0.01,
        registry_model_name="student_performance_prediction",
    )
    model = _FittedModel()
    trainer = SimpleNamespace(models={"LinearRegression": model})
    results = {
        "LinearRegression": {
            "test_r2": 0.9,
            "test_rmse": 1.2,
        }
    }
    best_metrics = results["LinearRegression"]
    training_data = np.array([[0.0], [1.0], [2.0]])
    model_registry = Mock()
    model_registry.register_model_version.return_value.version = "3"
    active_run = SimpleNamespace(info=SimpleNamespace(run_id="mlflow-run-id"))
    model_info = SimpleNamespace(model_uri="models:/logged-model-id")

    monkeypatch.setattr(training_step_module.mlflow, "active_run", lambda: active_run)
    log_params = Mock()
    log_metrics = Mock()
    monkeypatch.setattr(training_step_module.mlflow, "log_params", log_params)
    monkeypatch.setattr(training_step_module.mlflow, "log_metrics", log_metrics)
    monkeypatch.setattr(training_step_module.mlflow, "set_tag", Mock())
    monkeypatch.setattr(
        training_step_module.mlflow_sklearn,
        "log_model",
        Mock(return_value=model_info),
    )
    monkeypatch.setattr(
        training_step_module,
        "infer_signature",
        Mock(return_value="model-signature"),
    )

    version = training_step_module._track_training_and_register_model(
        config=config,
        trainer=trainer,
        results=results,
        best_model_name="LinearRegression",
        best_model=model,
        best_metrics=best_metrics,
        x_train=training_data,
        model_registry=model_registry,
    )

    assert version == "3"
    assert log_params.call_count == 2
    log_metrics.assert_called_once_with(
        {
            "model.LinearRegression.test_r2": 0.9,
            "model.LinearRegression.test_rmse": 1.2,
            "best_model.test_r2": 0.9,
            "best_model.test_rmse": 1.2,
        }
    )
    model_registry.register_model_version.assert_called_once()
    registry_args = model_registry.register_model_version.call_args.kwargs
    assert registry_args["name"] == config.registry_model_name
    assert registry_args["model_source_uri"] == model_info.model_uri
    assert registry_args["metadata"].mlflow_run_id == active_run.info.run_id

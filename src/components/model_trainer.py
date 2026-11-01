"""Model training, evaluation, and selection for student performance prediction."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import yaml
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsRegressor

from utils.logger import get_logger
from utils.utils import save_object

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "model_training_config.yaml"
logger = get_logger()


@dataclass(frozen=True)
class ModelTrainingConfig:
    """Configuration for model training, evaluation, and selection."""

    output_dir: Path
    experiment_name: str
    random_state: int
    cv_folds: int
    n_jobs: int
    models: dict[str, dict[str, Any]]
    metrics: dict[str, Any]
    selection_criterion: str
    higher_is_better: bool
    min_improvement: float

    required: ClassVar[frozenset[str]] = frozenset(
        {"output_dir", "experiment_name", "random_state"}
    )

    @classmethod
    def from_yaml(
        cls, config_path: Path | str = DEFAULT_CONFIG_PATH
    ) -> ModelTrainingConfig:
        """Load and validate model training settings from YAML.

        Args:
            config_path: Path to the YAML configuration file.

        Returns:
            A validated ModelTrainingConfig instance.
        """

        path = Path(config_path)
        if not path.exists():
            logger.error("Model training config not found", path=str(path))
            raise FileNotFoundError(f"Model training config not found: {path}")

        try:
            with path.open("r", encoding="utf-8") as config_file:
                raw = yaml.safe_load(config_file) or {}
        except yaml.YAMLError as error:
            logger.error("Failed to parse model training YAML", path=str(path))
            raise ValueError(f"Invalid model training YAML: {path}") from error

        config = raw.get("config", {})
        models = raw.get("models", {})
        metrics = raw.get("metrics", {})
        selection = raw.get("selection", {})

        if not isinstance(config, dict):
            raise ValueError("Model training config must be a mapping")

        missing = cls.required.difference(config)
        if missing:
            logger.error("Missing model training config keys", missing=sorted(missing))
            raise ValueError(f"Missing model training config keys: {sorted(missing)}")

        return cls(
            output_dir=_resolve_path(config["output_dir"]),
            experiment_name=str(config["experiment_name"]),
            random_state=int(config["random_state"]),
            cv_folds=int(config.get("cv_folds", 5)),
            n_jobs=int(config.get("n_jobs", -1)),
            models=models,
            metrics=metrics,
            selection_criterion=str(selection.get("criterion", "r2_score")),
            higher_is_better=bool(selection.get("higher_is_better", True)),
            min_improvement=float(selection.get("min_improvement", 0.01)),
        )


def _resolve_path(value: str | Path) -> Path:
    """Resolve relative configuration paths from the project root."""

    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


class ModelTrainer:
    """Train, evaluate, and select the best regression model."""

    def __init__(self, config_path: Path | str = DEFAULT_CONFIG_PATH) -> None:
        """Initialize model trainer from the configured YAML file.

        Args:
            config_path: Path to the YAML configuration file.
        """

        self.config = ModelTrainingConfig.from_yaml(config_path)
        self.models: dict[str, Any] = {}
        self.results: dict[str, dict[str, float]] = {}

    def initialize_models(self) -> dict[str, Any]:
        """Initialize all configured models with their hyperparameters.

        Returns:
            Dictionary mapping model names to initialized model instances.
        """

        models = {}

        if "linear_regression" in self.config.models:
            params = self.config.models["linear_regression"]
            models["LinearRegression"] = LinearRegression(**params)
            logger.info("LinearRegression model initialized", params=params)

        if "knn_regression" in self.config.models:
            params = self.config.models["knn_regression"]
            models["KNNRegression"] = KNeighborsRegressor(**params)
            logger.info("KNNRegression model initialized", params=params)

        self.models = models
        logger.info("All models initialized", model_count=len(models))
        return models

    def evaluate_model(
        self,
        model: Any,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_test: np.ndarray,
        y_test: np.ndarray,
    ) -> dict[str, float]:
        """Train a model and compute evaluation metrics.

        Args:
            model: The model instance to train.
            x_train: Training features.
            y_train: Training labels.
            x_test: Test features.
            y_test: Test labels.

        Returns:
            Dictionary containing computed metrics.
        """

        # Train the model
        model.fit(x_train, y_train)

        # Generate predictions
        y_train_pred = model.predict(x_train)
        y_test_pred = model.predict(x_test)

        # Calculate metrics
        metrics = {
            "train_r2": float(r2_score(y_train, y_train_pred)),
            "test_r2": float(r2_score(y_test, y_test_pred)),
            "train_mae": float(mean_absolute_error(y_train, y_train_pred)),
            "test_mae": float(mean_absolute_error(y_test, y_test_pred)),
            "train_mse": float(mean_squared_error(y_train, y_train_pred)),
            "test_mse": float(mean_squared_error(y_test, y_test_pred)),
            "train_rmse": float(np.sqrt(mean_squared_error(y_train, y_train_pred))),
            "test_rmse": float(np.sqrt(mean_squared_error(y_test, y_test_pred))),
        }

        # Cross-validation score
        try:
            cv_scores = cross_val_score(
                model,
                x_train,
                y_train,
                cv=self.config.cv_folds,
                scoring="r2",
                n_jobs=self.config.n_jobs,
            )
            metrics["cv_r2_mean"] = float(cv_scores.mean())
            metrics["cv_r2_std"] = float(cv_scores.std())
        except Exception as exc:
            logger.warning("Cross-validation failed", error=str(exc))
            metrics["cv_r2_mean"] = 0.0
            metrics["cv_r2_std"] = 0.0

        return metrics

    def train_all_models(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_test: np.ndarray,
        y_test: np.ndarray,
    ) -> dict[str, dict[str, float]]:
        """Train all configured models and collect their metrics.

        Args:
            x_train: Training features.
            y_train: Training labels.
            x_test: Test features.
            y_test: Test labels.

        Returns:
            Dictionary mapping model names to their evaluation metrics.
        """

        logger.info("Starting model training", model_count=len(self.models))
        results = {}

        for model_name, model in self.models.items():
            logger.info("Training model", model_name=model_name)
            try:
                metrics = self.evaluate_model(model, x_train, y_train, x_test, y_test)
                results[model_name] = metrics
                logger.info(
                    "Model trained successfully",
                    model_name=model_name,
                    test_r2=metrics["test_r2"],
                    test_rmse=metrics["test_rmse"],
                    test_mae=metrics["test_mae"],
                )
            except Exception as exc:
                logger.error("Model training failed", model_name=model_name, error=str(exc))
                results[model_name] = {"error": str(exc)}

        self.results = results
        logger.info("All models trained", successful_count=len(results))
        return results

    def select_best_model(self) -> tuple[str, Any, dict[str, float]]:
        """Select the best model based on the configured criterion.

        Returns:
            Tuple of (best_model_name, best_model_instance, best_metrics).

        Raises:
            ValueError: If no models were successfully trained.
        """

        if not self.results:
            logger.error("No models to select from")
            raise ValueError("No models were trained successfully")

        # Filter out failed models
        valid_results = {
            name: metrics
            for name, metrics in self.results.items()
            if "error" not in metrics
        }

        if not valid_results:
            logger.error("All models failed training")
            raise ValueError("All models failed during training")

        # Select based on criterion
        criterion = self.config.selection_criterion
        metric_key = f"test_{criterion}" if not criterion.startswith("test_") else criterion

        best_model_name = max(
            valid_results,
            key=lambda name: valid_results[name].get(metric_key, float("-inf"))
            if self.config.higher_is_better
            else -valid_results[name].get(metric_key, float("inf")),
        )

        best_model = self.models[best_model_name]
        best_metrics = valid_results[best_model_name]

        logger.info(
            "Best model selected",
            model_name=best_model_name,
            criterion=criterion,
            value=best_metrics.get(metric_key),
        )

        return best_model_name, best_model, best_metrics

    def save_model(self, model: Any, model_name: str) -> Path:
        """Save the trained model to disk.

        Args:
            model: The trained model instance.
            model_name: Name of the model for the filename.

        Returns:
            Path to the saved model file.
        """

        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        model_path = self.config.output_dir / f"{model_name.lower()}_model.dill"
        save_object(model_path, model)
        logger.info("Model saved", model_name=model_name, path=str(model_path))
        return model_path

    def save_results(self) -> Path:
        """Save training results and metrics to JSON.

        Returns:
            Path to the saved results file.
        """

        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        results_path = self.config.output_dir / "training_results.json"

        results_path.write_text(
            json.dumps(self.results, indent=2, default=str), encoding="utf-8"
        )
        logger.info("Training results saved", path=str(results_path))
        return results_path


__all__ = ["ModelTrainer"]

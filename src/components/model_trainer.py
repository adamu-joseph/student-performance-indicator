"""Model training, evaluation, and selection for student performance prediction."""

from __future__ import annotations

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

PROJECT_ROOT = Path(__file__).resolve().parents[2]

logger = get_logger()


@dataclass(frozen=True)
class ModelTrainingConfig:
    """Configuration for model training, evaluation, and selection."""

    experiment_name: str
    random_state: int
    cv_folds: int
    n_jobs: int
    active_models: [str]
    models_settings: dict[str, dict[str, Any]]
    metrics: dict[str, Any]
    selection_criterion: str
    higher_is_better: bool
    min_improvement: float

    required: ClassVar[frozenset[str]] = frozenset({"experiment_name", "random_state"})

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
        if not isinstance(models, dict):
            raise ValueError("Model training config must be a mapping")
        if not isinstance(metrics, dict):
            raise ValueError("Model training config must be a mapping")
        if not isinstance(selection, dict):
            raise ValueError("Model training config must be a mapping")
        

        missing = cls.required.difference(config)
        if missing:
            logger.error("Missing model training config keys", missing=sorted(missing))
            raise ValueError(f"Missing model training config keys: {sorted(missing)}")

        return cls(
            experiment_name=str(config["experiment_name"]),
            random_state=int(config["random_state"]),
            cv_folds=int(config.get("cv_folds", 5)),
            n_jobs=int(config.get("n_jobs", -1)),
            active_models=models.get("active_models")
            models_settings=models.get("settings"),
            metrics=metrics,
            selection_criterion=str(selection.get("criterion", "r2_score")),
            higher_is_better=bool(selection.get("higher_is_better", True)),
            min_improvement=float(selection.get("min_improvement", 0.01)),
        )


class ModelTrainer:
    """Train, evaluate, and select the best regression model."""

    def __init__(self, config: ModelTrainingConfig) -> None:
        """Initialize model trainer with the provided configuration.

        Args:
            config: A validated ModelTrainingConfig instance.
        """
        self.config = config
        self.models: dict[str, Any] = {}
        self.results: dict[str, dict[str, float]] = {}

    def initialize_models(self) -> dict[str, Any]:
        """Initialize all configured models with their hyperparameters.

        Returns:
            Dictionary mapping model names to initialized model instances.
        """

        models = {}

        if "linear_regression" in self.config.active_models:
            params = self.config.models_settings["linear_regression"]
            models["LinearRegression"] = LinearRegression(**params)
            logger.info("LinearRegression model initialized", params=params)

        if "knn_regression" in self.config.active_models:
            params = self.config.models_settings["knn_regression"]
            models["KNNRegression"] = KNeighborsRegressor(**params)
            logger.info("KNNRegression model initialized", params=params)

        self.models = models
        logger.info("All models initialized", model_count=len(models))
        return models

    def _fit_model(self, model: Any, x_train: np.ndarray, y_train: np.ndarray) -> Any:
        """Fit a model on training data.

        Args:
            model: The model instance to train.
            x_train: Training features.
            y_train: Training labels.

        Returns:
            The fitted model instance.
        """
        model.fit(x_train, y_train)
        return model

    def _predict(self, model: Any, x: np.ndarray) -> np.ndarray:
        """Generate predictions using a fitted model.

        Args:
            model: The fitted model instance.
            x: Feature array to predict on.

        Returns:
            Array of predictions.
        """
        predictions: np.ndarray = model.predict(x)
        return predictions

    def _calculate_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        prefix: str = "test",
    ) -> dict[str, float]:
        """Calculate regression metrics for predictions.

        Args:
            y_true: True target values.
            y_pred: Predicted target values.
            prefix: Prefix for metric names (train or test).

        Returns:
            Dictionary of calculated metrics.
        """
        return {
            f"{prefix}_r2": float(r2_score(y_true, y_pred)),
            f"{prefix}_mae": float(mean_absolute_error(y_true, y_pred)),
            f"{prefix}_mse": float(mean_squared_error(y_true, y_pred)),
            f"{prefix}_rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        }

    def _cross_validate(
        self, model: Any, x_train: np.ndarray, y_train: np.ndarray
    ) -> dict[str, float]:
        """Perform cross-validation on training data.

        Args:
            model: The model instance (fitted or unfitted).
            x_train: Training features.
            y_train: Training labels.

        Returns:
            Dictionary with cross-validation mean and std.
        """
        scoring = self.config.metrics.primary
        if scoring == "r2_score":
            abr = 'r2' #abbreviation
        elif scoring == "mean_absolute_error":
            abr = "mae"
        elif scoring == "mean_squared_error":
            abr = "mse"
        elif scoring == "root_mean_squared_error":
            abr = "rmse"
        else:
            logger.error("Unknown primary metric", metric=scoring)
            raise ValueError("Unknown primary metric", metric=scoring)

        try:
            cv_scores = cross_val_score(
                model,
                x_train,
                y_train,
                cv=self.config.cv_folds,
                scoring=scoring,
                n_jobs=self.config.n_jobs,
            )
            return {
                "cv_mean": float(cv_scores.mean()),
                "cv_std": float(cv_scores.std()),
            }
        except Exception as exc:
            logger.warning("Cross-validation failed", error=str(exc))
            return {f"cv_{abr}_mean": 0.0, f"cv_{abr}_std": 0.0}

    def _evaluate_predictions(
        self,
        y_train: np.ndarray,
        y_train_pred: np.ndarray,
        y_test: np.ndarray,
        y_test_pred: np.ndarray,
    ) -> dict[str, float]:
        """Calculate metrics for train and test predictions.

        Args:
            y_train: True training labels.
            y_train_pred: Predicted training labels.
            y_test: True test labels.
            y_test_pred: Predicted test labels.

        Returns:
            Combined dictionary of train and test metrics.
        """
        train_metrics = self._calculate_metrics(y_train, y_train_pred, prefix="train")
        test_metrics = self._calculate_metrics(y_test, y_test_pred, prefix="test")
        return {**train_metrics, **test_metrics}

    def evaluate_model(
        self,
        model: Any,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_test: np.ndarray,
        y_test: np.ndarray,
    ) -> dict[str, float]:
        """Train a model and compute evaluation metrics.

        Orchestrates the complete evaluation pipeline:
        1. Fit model on training data
        2. Generate predictions for train and test sets
        3. Calculate metrics for both sets
        4. Run cross-validation
        5. Combine all metrics

        Args:
            model: The model instance to train.
            x_train: Training features.
            y_train: Training labels.
            x_test: Test features.
            y_test: Test labels.

        Returns:
            Dictionary containing all computed metrics.
        """
        # Fit the model
        model = self._fit_model(model, x_train, y_train)

        # Generate predictions
        y_train_pred = self._predict(model, x_train)
        y_test_pred = self._predict(model, x_test)

        # Calculate metrics for both sets
        prediction_metrics = self._evaluate_predictions(
            y_train, y_train_pred, y_test, y_test_pred
        )

        # Perform cross-validation
        cv_metrics = self._cross_validate(model, x_train, y_train)

        # Combine all metrics
        return {**prediction_metrics, **cv_metrics}

    def train_all_models(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_test: np.ndarray,
        y_test: np.ndarray,
    ) -> dict[str, dict[str, float | str]]:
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
                logger.error(
                    "Model training failed", model_name=model_name, error=str(exc)
                )
                # Store error as string in a float dict - type system will allow this
                results[model_name] = {"error": str(exc)}  # type: ignore[dict-item]

        self.results = results
        logger.info("All models trained", successful_count=len(results))
        # Return results with proper type annotation
        return results  # type: ignore[return-value]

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
        metric_key = (
            f"test_{criterion}" if not criterion.startswith("test_") else criterion
        )

        best_model_name = max(
            valid_results,
            key=lambda name: (
                valid_results[name].get(metric_key, float("-inf"))
                if self.config.higher_is_better
                else -valid_results[name].get(metric_key, float("inf"))
            ),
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


__all__ = ["ModelTrainingConfig", "ModelTrainer"]

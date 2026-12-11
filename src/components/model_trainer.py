"""Model training, evaluation, and selection for student performance prediction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar
import time

import numpy as np
import yaml
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, cross_val_score
from sklearn.neighbors import KNeighborsRegressor

from utils.logger import ProjectLogger, get_logger


@dataclass(frozen=True)
class ModelTrainingConfig:
    """Configuration for model training, evaluation, and selection."""

    experiment_name: str
    random_state: int
    cv_folds: int
    n_jobs: int
    use_random_search: bool
    n_iter: int
    verbose: int
    active_models: tuple[str, ...]
    models_settings: dict[str, dict[str, Any]]
    search_spaces: dict[str, dict[str, list[Any]]]
    metrics: dict[str, Any]
    selection_criterion: str
    higher_is_better: bool
    min_improvement: float
    registry_model_name: str = "student_performance_prediction"

    required: ClassVar[frozenset[str]] = frozenset({"experiment_name", "random_state"})
    logger: ClassVar[ProjectLogger] = get_logger()

    @classmethod
    def from_yaml(
        cls, config_path: Path | str, logger: ProjectLogger | None = None
    ) -> ModelTrainingConfig:
        """Load and validate model training settings from YAML.

        Args:
            config_path: Path to the YAML configuration file.
            logger: Logger instance to use for logging.

        Returns:
            A validated ModelTrainingConfig instance.
        """
        cls.logger = logger or get_logger()

        cls.logger.info("Loading model training configuration", path=str(config_path))

        path = Path(config_path)
        if not path.exists():
            cls.logger.error("Model training config not found", path=str(path))
            raise FileNotFoundError(f"Model training config not found: {path}")

        try:
            with path.open("r", encoding="utf-8") as config_file:
                raw = yaml.safe_load(config_file) or {}
        except yaml.YAMLError as error:
            cls.logger.error("Failed to parse model training YAML", path=str(path))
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
            cls.logger.error(
                "Missing model training config keys", missing=sorted(missing)
            )
            raise ValueError(f"Missing model training config keys: {sorted(missing)}")

        cls.logger.info("Model training configuration loaded successfully")

        return cls(
            experiment_name=str(config["experiment_name"]),
            random_state=int(config["random_state"]),
            cv_folds=int(config.get("cv_folds", 5)),
            n_jobs=int(config.get("n_jobs", -1)),
            use_random_search=bool(config.get("use_random_search", True)),
            n_iter=int(config.get("n_iter", 20)),
            verbose=int(config.get("verbose", 1)),
            active_models=tuple(models.get("active_models", [])),
            models_settings=models.get("settings", {}),
            search_spaces=models.get("search_spaces", {}),
            metrics=metrics,
            selection_criterion=str(selection.get("criterion", "r2_score")),
            higher_is_better=bool(selection.get("higher_is_better", True)),
            min_improvement=float(selection.get("min_improvement", 0.01)),
            registry_model_name=str(
                config.get("registry_model_name", config["experiment_name"])
            ),
        )


class ModelTrainer:
    """Train, evaluate, and select the best regression model."""

    def __init__(self, config: ModelTrainingConfig, logger: ProjectLogger) -> None:
        """Initialize model trainer with the provided configuration.

        Args:
            config: A validated ModelTrainingConfig instance.
            logger: Logger instance to use for logging.
        """
        self.config = config
        self.models: dict[str, Any] = {}
        self.results: dict[str, dict[str, float]] = {}
        self.best_params: dict[str, dict[str, Any]] = {}
        self.default_primary_score = "r2_score"
        self.logger = logger

        # Map display names to model keys
        # schema: {model_name: name_in_config}
        self.model_key_map = {
            "LinearRegression": "linear_regression",
            "KNNRegression": "knn_regression",
        }

    def initialize_models(self) -> dict[str, Any]:
        """Initialize all configured models with their hyperparameters.

        Returns:
            Dictionary mapping model names to initialized model instances.
        """

        models = {}

        if "linear_regression" in self.config.active_models:
            params = self.config.models_settings["linear_regression"]
            models["LinearRegression"] = LinearRegression(**params)
            self.logger.info("LinearRegression model initialized", params=params)

        if "knn_regression" in self.config.active_models:
            params = self.config.models_settings["knn_regression"]
            models["KNNRegression"] = KNeighborsRegressor(**params)
            self.logger.info("KNNRegression model initialized", params=params)

        self.models = models
        self.logger.info("All models initialized", model_count=len(models))
        return models

    def _get_param_distribution(self, model_key: str) -> dict[str, list[Any]] | None:
        """Get hyperparameter search space for a model.

        Args:
            model_key: The model key (e.g., 'linear_regression', 'knn_regression').

        Returns:
            Dictionary mapping parameter names to lists of values, or None if not defined.
        """
        return self.config.search_spaces.get(model_key)

    def _fit_model(self, model: Any, x_train: np.ndarray, y_train: np.ndarray) -> Any:
        """Fit a model on training data.

        Args:
            model: The model instance to train.
            x_train: Training features.
            y_train: Training labels.

        Returns:
            The fitted model instance.
        """
        self.logger.info(
            "Fitting model",
            model_type=type(model).__name__,
            train_samples=len(x_train),
            features=x_train.shape[1],
        )

        try:
            model.fit(x_train, y_train)
            self.logger.info("Model fitted successfully")
            return model
        except Exception as exc:
            self.logger.error("Model fitting failed", error=str(exc))
            raise

    def _predict(self, model: Any, x: np.ndarray) -> np.ndarray:
        """Generate predictions using a fitted model.

        Args:
            model: The fitted model instance.
            x: Feature array to predict on.

        Returns:
            Array of predictions.
        """
        self.logger.debug(
            "Generating predictions",
            model_type=type(model).__name__,
            sample_count=len(x),
        )

        try:
            predictions: np.ndarray = model.predict(x)
            self.logger.debug("Predictions generated successfully")
            return predictions
        except Exception as exc:
            self.logger.error("Prediction generation failed", error=str(exc))
            raise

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
        self.logger.info(
            "Starting cross-validation",
            cv_folds=self.config.cv_folds,
            train_samples=len(x_train),
        )

        scoring = self.config.metrics.get("primary", "")
        if not scoring:
            self.logger.warning(
                "No primary scoring defined, using default",
                default_primary_scoring="r2_score",
            )
            scoring = self.default_primary_score

        # Map metric name to abbreviation and sklearn scoring string
        metric_map = {
            "r2_score": ("r2", "r2"),
            "mean_absolute_error": ("mae", "neg_mean_absolute_error"),
            "mean_squared_error": ("mse", "neg_mean_squared_error"),
            "root_mean_squared_error": ("rmse", "neg_root_mean_squared_error"),
        }

        if scoring not in metric_map:
            self.logger.error("Unknown primary metric", metric=scoring)
            raise ValueError(f"Unknown primary metric: {scoring}")

        abr, sklearn_scoring = metric_map[scoring]

        try:
            cv_scores = cross_val_score(
                model,
                x_train,
                y_train,
                cv=self.config.cv_folds,
                scoring=sklearn_scoring,
                n_jobs=self.config.n_jobs,
            )

            # If using negative metrics, convert back to positive
            if sklearn_scoring.startswith("neg_"):
                cv_scores = -cv_scores

            result = {
                f"cv_{abr}_mean": float(cv_scores.mean()),
                f"cv_{abr}_std": float(cv_scores.std()),
            }

            self.logger.info(
                "Cross-validation complete",
                mean=result[f"cv_{abr}_mean"],
                std=result[f"cv_{abr}_std"],
            )

            return result
        except Exception as exc:
            self.logger.error("Cross-validation failed", error=str(exc), exc_info=True)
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
        model_name: str,
        model: Any,
        model_key: str,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_test: np.ndarray,
        y_test: np.ndarray,
    ) -> tuple[Any, dict[str, float]]:
        """Train a model with optional hyperparameter tuning and compute metrics.

        Orchestrates the complete evaluation pipeline:
        1. Optionally perform RandomizedSearchCV for hyperparameter tuning
        2. Fit model on training data (or use best model from search)
        3. Generate predictions for train and test sets
        4. Calculate metrics for both sets
        5. Run cross-validation
        6. Combine all metrics

        Args:
            model_name: Display name of the model.
            model: The model instance to train.
            model_key: The model key for looking up search space.
            x_train: Training features.
            y_train: Training labels.
            x_test: Test features.
            y_test: Test labels.

        Returns:
            Tuple of (fitted_model, metrics_dict).
        """
        # Use RandomizedSearchCV if enabled and search space is defined
        if self.config.use_random_search:
            param_dist = self._get_param_distribution(model_key)

            if param_dist:
                self.logger.info(
                    "Starting RandomizedSearchCV",
                    model_name=model_name,
                    n_iter=self.config.n_iter,
                    cv_folds=self.config.cv_folds,
                )

                # Get primary metric for scoring
                scoring = self.config.metrics.get("primary", "r2_score")
                metric_map = {
                    "r2_score": "r2",
                    "mean_absolute_error": "neg_mean_absolute_error",
                    "mean_squared_error": "neg_mean_squared_error",
                    "root_mean_squared_error": "neg_root_mean_squared_error",
                }
                sklearn_scoring = metric_map.get(scoring, "r2")

                # Perform randomized search
                random_search = RandomizedSearchCV(
                    estimator=model,
                    param_distributions=param_dist,
                    n_iter=self.config.n_iter,
                    cv=self.config.cv_folds,
                    scoring=sklearn_scoring,
                    n_jobs=self.config.n_jobs,
                    random_state=self.config.random_state,
                    verbose=self.config.verbose,
                    return_train_score=True,
                )

                start_time = time.time()

                random_search.fit(x_train, y_train)

                end_time = time.time()
                time_elapsed = end_time - start_time

                # Use best estimator
                model = random_search.best_estimator_
                best_params = random_search.best_params_

                self.logger.info(
                    "RandomizedSearchCV completed",
                    model_name=model_name,
                    best_params=best_params,
                    best_score=random_search.best_score_,
                    time_elapsed=time_elapsed,
                )

                # Store best parameters
                self.best_params[model_name] = best_params
            else:
                self.logger.info(
                    "No search space defined, using default parameters",
                    model_name=model_name,
                )
                start_time = time.time()

                model = self._fit_model(model, x_train, y_train)

                end_time = time.time()
                time_elapsed = end_time - start_time
        else:
            # Standard training without hyperparameter search
            self.logger.info("Training with default parameters", model_name=model_name)

            start_time = time.time()

            model = self._fit_model(model, x_train, y_train)

            end_time = time.time()
            time_elapsed = end_time - start_time

        # Generate predictions
        y_train_pred = self._predict(model, x_train)
        y_test_pred = self._predict(model, x_test)

        # Calculate metrics for both sets
        prediction_metrics = self._evaluate_predictions(
            y_train, y_train_pred, y_test, y_test_pred
        )

        # Perform cross-validation on final model
        cv_metrics = self._cross_validate(model, x_train, y_train)

        # Combine all metrics
        metrics = {"time_elapsed": time_elapsed, **prediction_metrics, **cv_metrics}

        return model, metrics

    def train_all_models(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_test: np.ndarray,
        y_test: np.ndarray,
    ) -> dict[str, dict[str, float | str]]:
        """Train all configured models with hyperparameter tuning and collect metrics.

        Args:
            x_train: Training features.
            y_train: Training labels.
            x_test: Test features.
            y_test: Test labels.

        Returns:
            Dictionary mapping model names to their evaluation metrics.
        """
        self.logger.info("Starting model training", model_count=len(self.models))
        results = {}

        for model_name, model in self.models.items():
            self.logger.info("Training model", model_name=model_name)
            try:
                # Get model key for search space lookup
                model_key = self.model_key_map.get(model_name)

                if not model_key:
                    self.logger.error(
                        "Could not find model in model key map", model_name=model_name
                    )
                    raise KeyError("Could not find model in model key map")

                # Train and evaluate with optional hyperparameter tuning
                fitted_model, metrics = self.evaluate_model(
                    model_name, model, model_key, x_train, y_train, x_test, y_test
                )

                # Update the stored model with the fitted/tuned version
                self.models[model_name] = fitted_model

                results[model_name] = metrics
                self.logger.info(
                    "Model trained successfully",
                    model_name=model_name,
                    test_r2=metrics.get("test_r2", "N/A"),
                    test_rmse=metrics.get("test_rmse", "N/A"),
                    test_mae=metrics.get("test_mae", "N/A"),
                    best_params=self.best_params.get(model_name, "default"),
                )
            except Exception as exc:
                self.logger.error(
                    "Model training failed", model_name=model_name, error=str(exc)
                )
                # Store error as string in a float dict - type system will allow this
                results[model_name] = {"error": str(exc)}  # type: ignore[dict-item]

        self.results = results
        self.logger.info("All models trained", successful_count=len(results))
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
            self.logger.error("No models to select from")
            raise ValueError("No models were trained successfully")

        # Filter out failed models
        valid_results = {
            name: metrics
            for name, metrics in self.results.items()
            if "error" not in metrics
        }

        if not valid_results:
            self.logger.error("All models failed training")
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

        self.logger.info(
            "Best model selected",
            model_name=best_model_name,
            criterion=criterion,
            value=best_metrics.get(metric_key),
        )

        return best_model_name, best_model, best_metrics


__all__ = ["ModelTrainingConfig", "ModelTrainer"]

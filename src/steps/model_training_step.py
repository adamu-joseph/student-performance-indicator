"""ZenML step for model training, evaluation, and best model selection."""

import json
from pathlib import Path
from typing import Annotated, Any

import mlflow
import numpy as np
from mlflow import sklearn as mlflow_sklearn
from mlflow.models import infer_signature
from zenml import step
from zenml.client import Client
from zenml.model_registries.base_model_registry import (
    BaseModelRegistry,
    ModelRegistryModelMetadata,
)

from components import ModelTrainer, ModelTrainingConfig
from utils.logger import get_logger

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "model_training_config.yaml"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "reports" / "training"
logger = get_logger()


def _get_mlflow_model_registry() -> BaseModelRegistry:
    """Return the active stack's MLflow registry or fail with a clear error."""
    stack = Client().active_stack
    if stack.experiment_tracker is None or stack.experiment_tracker.flavor != "mlflow":
        raise RuntimeError(
            "Model training requires an MLflow experiment tracker on the active ZenML stack."
        )
    if stack.model_registry is None or stack.model_registry.flavor != "mlflow":
        raise RuntimeError(
            "Model training requires an MLflow model registry on the active ZenML stack."
        )
    return stack.model_registry


def _mlflow_parameter_value(value: Any) -> str:
    """Convert model/config values into stable MLflow parameter strings."""
    if isinstance(value, (str, int, float, bool)) or value is None:
        return str(value)
    return json.dumps(value, sort_keys=True, default=str)


def _track_training_and_register_model(
    *,
    config: ModelTrainingConfig,
    trainer: ModelTrainer,
    results: dict[str, dict[str, Any]],
    best_model_name: str,
    best_model: Any,
    best_metrics: dict[str, float],
    x_train: np.ndarray,
    model_registry: BaseModelRegistry,
) -> str:
    """Log the training run and register its selected model in MLflow."""
    active_run = mlflow.active_run()
    if active_run is None:
        raise RuntimeError(
            "No active MLflow run. Ensure model_training_step uses the configured "
            "ZenML experiment tracker."
        )

    mlflow.set_tag("training_experiment", config.experiment_name)
    mlflow.set_tag("best_model", best_model_name)
    mlflow.log_params(
        {
            "training.random_state": config.random_state,
            "training.cv_folds": config.cv_folds,
            "training.use_random_search": config.use_random_search,
            "training.n_iter": config.n_iter,
            "training.selection_criterion": config.selection_criterion,
            "training.registry_model_name": config.registry_model_name,
        }
    )

    metrics_to_log: dict[str, float] = {}
    for model_name, model_metrics in results.items():
        if "error" in model_metrics:
            mlflow.set_tag(f"model.{model_name}.status", "failed")
            mlflow.set_tag(
                f"model.{model_name}.error", str(model_metrics["error"])[:500]
            )
            continue

        mlflow.set_tag(f"model.{model_name}.status", "trained")
        model = trainer.models[model_name]
        if hasattr(model, "get_params"):
            mlflow.log_params(
                {
                    f"model.{model_name}.{key}": _mlflow_parameter_value(value)
                    for key, value in model.get_params(deep=False).items()
                }
            )
        metrics_to_log.update(
            {
                f"model.{model_name}.{metric_name}": float(value)
                for metric_name, value in model_metrics.items()
                if isinstance(value, (int, float))
            }
        )

    metrics_to_log.update(
        {f"best_model.{name}": float(value) for name, value in best_metrics.items()}
    )
    mlflow.log_metrics(metrics_to_log)

    input_example = x_train[: min(5, len(x_train))]
    model_info = mlflow_sklearn.log_model(
        sk_model=best_model,
        name="best_model",
        input_example=input_example,
        signature=infer_signature(input_example, best_model.predict(input_example)),
    )
    registry_metadata = ModelRegistryModelMetadata.model_validate(
        {
            "mlflow_run_id": active_run.info.run_id,
            "training_experiment": config.experiment_name,
            "best_model_name": best_model_name,
            **{f"metric_{name}": str(value) for name, value in best_metrics.items()},
        }
    )
    metric_key = (
        config.selection_criterion
        if config.selection_criterion.startswith("test_")
        else f"test_{config.selection_criterion}"
    )
    registered_version = model_registry.register_model_version(
        name=config.registry_model_name,
        model_source_uri=model_info.model_uri,
        description=(
            f"Selected {best_model_name} for {config.experiment_name}; "
            f"{metric_key}={best_metrics.get(metric_key)}"
        ),
        metadata=registry_metadata,
    )
    version = str(registered_version.version)
    mlflow.set_tag("registered_model_name", config.registry_model_name)
    mlflow.set_tag("registered_model_version", version)
    logger.info(
        "Best model registered in MLflow",
        model_name=config.registry_model_name,
        model_version=version,
        model_uri=model_info.model_uri,
    )
    return version


@step
def model_training_config_step(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
) -> Annotated[ModelTrainingConfig, "training_config"]:
    """Load and validate the model training configuration.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        A validated ModelTrainingConfig instance.

    Raises:
        FileNotFoundError: If configuration file is not found.
        ValueError: If configuration is invalid.
    """
    logger.info("Loading model training config", config_path=str(config_path))

    try:
        config = ModelTrainingConfig.from_yaml(config_path, logger)
        logger.info("Model training configuration loaded successfully")
        return config

    except FileNotFoundError as exc:
        logger.error("Config loading failed: file not found", error=str(exc))
        raise
    except ValueError as exc:
        logger.error("Config loading failed: validation error", error=str(exc))
        raise
    except Exception as exc:
        logger.error("Config loading failed: unexpected error", error=str(exc))
        raise


@step(experiment_tracker="mlflow_tracker")
def model_training_step(
    x_train: np.ndarray,
    x_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    config: ModelTrainingConfig,
) -> tuple[
    Annotated[Any, "best_model"],
    Annotated[str, "best_model_name"],
    Annotated[dict[str, dict[str, float]], "training_results"],
]:
    """Train multiple models and select the best performer.

    This step orchestrates the complete model training pipeline:
    1. Initializes all configured models (LinearRegression, KNNRegression)
    2. Trains each model with cross-validation
    3. Evaluates models using MAE, RMSE, and R² metrics
    4. Selects the best model based on configured criterion
    5. Returns best model, name, and all training results as ZenML artifacts

    ZenML automatically serializes and stores all returned artifacts.

    Args:
        x_train: Training features array from feature engineering step.
        x_test: Test features array from feature engineering step.
        y_train: Training labels array from feature engineering step.
        y_test: Test labels array from feature engineering step.
        config: A validated ModelTrainingConfig instance.

    Returns:
        Tuple of (best_model, best_model_name, training_results) as ZenML artifacts.
    """
    logger.info(
        "Starting model training",
        train_samples=len(x_train),
        test_samples=len(x_test),
        features=x_train.shape[1],
    )

    try:
        model_registry = _get_mlflow_model_registry()

        # Initialize model trainer with config
        trainer = ModelTrainer(config, logger)

        # Initialize all models
        logger.info("Initializing models")
        models = trainer.initialize_models()
        logger.info("Models initialized", model_count=len(models))

        # Train all models
        logger.info("Training all models")
        results = trainer.train_all_models(x_train, y_train, x_test, y_test)

        # Log summary of all models
        for model_name, metrics in results.items():
            if "error" not in metrics:
                logger.info(
                    "Model results",
                    model_name=model_name,
                    test_r2=metrics.get("test_r2"),
                    test_rmse=metrics.get("test_rmse"),
                    test_mae=metrics.get("test_mae"),
                    cv_r2_mean=metrics.get("cv_r2_mean"),
                )
            else:
                logger.warning(
                    "Model training failed",
                    model_name=model_name,
                    error=metrics["error"],
                )

        # Select best model
        logger.info("Selecting best model")
        best_model_name, best_model, best_metrics = trainer.select_best_model()

        logger.info(
            "Best model selected",
            model_name=best_model_name,
            test_r2=best_metrics["test_r2"],
            test_rmse=best_metrics["test_rmse"],
            test_mae=best_metrics["test_mae"],
            cv_r2_mean=best_metrics.get("cv_r2_mean"),
            cv_r2_std=best_metrics.get("cv_r2_std"),
        )

        logger.info(
            "Model training complete",
            best_model=best_model_name,
            models_trained=len(results),
        )

        model_version = _track_training_and_register_model(
            config=config,
            trainer=trainer,
            results=results,
            best_model_name=best_model_name,
            best_model=best_model,
            best_metrics=best_metrics,
            x_train=x_train,
            model_registry=model_registry,
        )
        logger.info(
            "MLflow tracking and model registration complete",
            model_name=config.registry_model_name,
            model_version=model_version,
        )

        # ZenML automatically handles artifact storage
        return best_model, best_model_name, results

    except ValueError as exc:
        logger.error("Model training failed: validation error", error=str(exc))
        raise
    except Exception as exc:
        logger.error("Model training failed: unexpected error", error=str(exc))
        raise


@step
def save_training_report_step(
    training_results: dict[str, dict[str, float]],
    best_model_name: str,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> Annotated[Path, "training_report_path"]:
    """Save training results to a JSON file for human readability.

    This step provides a convenient JSON export of training results.
    The results dictionary is already stored as a ZenML artifact;
    this creates an additional human-readable JSON file.

    Args:
        training_results: Dictionary mapping model names to metrics.
        best_model_name: Name of the selected best model.
        output_dir: Directory to save the training report (optional).

    Returns:
        Path to the saved training report JSON file.
    """
    logger.info("Saving training report", output_dir=str(output_dir))

    try:
        # Create output directory
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Prepare report with best model highlighted
        report = {
            "best_model": best_model_name,
            "models": training_results,
        }

        # Save to JSON
        report_file = output_path / "training_report.json"
        with report_file.open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        logger.info("Training report saved", report_path=str(report_file))
        return report_file

    except Exception as exc:
        logger.error("Failed to save training report", error=str(exc))
        raise


__all__ = [
    "model_training_config_step",
    "model_training_step",
    "save_training_report_step",
]

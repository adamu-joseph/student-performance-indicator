"""ZenML step for model training, evaluation, and best model selection."""

import json
from pathlib import Path
from typing import Annotated, Any, Dict, Tuple, Union

import numpy as np
from zenml import step

from components import ModelTrainer, ModelTrainingConfig
from utils.logger import get_logger

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "model_training_config.yaml"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "reports" / "training"
logger = get_logger()


@step
def model_training_config_step(
    config_path: Union[str, Path] = DEFAULT_CONFIG_PATH,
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


@step
def model_training_step(
    x_train: np.ndarray,
    x_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    config: ModelTrainingConfig,
) -> Tuple[
    Annotated[Any, "best_model"],
    Annotated[str, "best_model_name"],
    Annotated[Dict[str, Dict[str, float]], "training_results"],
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
    training_results: Dict[str, Dict[str, float]],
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

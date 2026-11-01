"""ZenML step for model training, evaluation, and best model selection."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import numpy as np
from zenml import step

from components.model_trainer import ModelTrainer
from utils.logger import get_logger

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "model_training_config.yaml"
logger = get_logger()


@step
def model_training_step(
    x_train_path: Path,
    x_test_path: Path,
    y_train_path: Path,
    y_test_path: Path,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
) -> tuple[
    Annotated[Path, "best_model_path"],
    Annotated[str, "best_model_name"],
    Annotated[Path, "training_results_path"],
]:
    """Train multiple models and select the best performer.

    This step orchestrates the complete model training pipeline:
    1. Loads processed training and test data
    2. Initializes all configured models (LinearRegression, KNNRegression)
    3. Trains each model with cross-validation
    4. Evaluates models using MAE, RMSE, and R² metrics
    5. Selects the best model based on configured criterion
    6. Saves the best model and training results

    Args:
        x_train_path: Path to training features numpy array.
        x_test_path: Path to test features numpy array.
        y_train_path: Path to training labels numpy array.
        y_test_path: Path to test labels numpy array.
        config_path: Path to the YAML configuration file for model training.

    Returns:
        Tuple of (best_model_path, best_model_name, training_results_path).
    """

    logger.info(
        "Starting model training step",
        x_train_path=str(x_train_path),
        y_train_path=str(y_train_path),
        config_path=str(config_path),
    )

    try:
        # Load processed data
        logger.info("Loading processed training data")
        x_train = np.load(x_train_path)
        x_test = np.load(x_test_path)
        y_train = np.load(y_train_path)
        y_test = np.load(y_test_path)

        logger.info(
            "Data loaded",
            train_samples=len(x_train),
            test_samples=len(x_test),
            features=x_train.shape[1],
        )

        # Initialize model trainer
        trainer = ModelTrainer(config_path=config_path)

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

        # Save best model
        logger.info("Saving best model")
        model_path = trainer.save_model(best_model, best_model_name)

        # Save training results
        logger.info("Saving training results")
        results_path = trainer.save_results()

        logger.info(
            "Model training step completed",
            best_model=best_model_name,
            model_path=str(model_path),
            results_path=str(results_path),
        )

        return model_path, best_model_name, results_path

    except FileNotFoundError as exc:
        logger.error("Model training failed: file not found", error=str(exc))
        raise
    except ValueError as exc:
        logger.error("Model training failed: validation error", error=str(exc))
        raise
    except Exception as exc:
        logger.error("Model training failed: unexpected error", error=str(exc))
        raise


__all__ = ["model_training_step"]

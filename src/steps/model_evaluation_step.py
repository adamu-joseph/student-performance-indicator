"""ZenML step for model evaluation, metrics computation, and performance analysis."""

from pathlib import Path
from typing import Annotated, Any, Dict, Tuple, Union

import numpy as np
from zenml import step

from components import ModelEvaluation, ModelEvaluationConfig
from utils.logger import get_logger

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "model_evaluation_config.yaml"
logger = get_logger()


@step
def model_evaluation_config_step(
    config_path: Union[str, Path] = DEFAULT_CONFIG_PATH,
) -> Annotated[ModelEvaluationConfig, "evaluation_config"]:
    """Load and validate the model evaluation configuration.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        A validated ModelEvaluationConfig instance.

    Raises:
        FileNotFoundError: If configuration file is not found.
        ValueError: If configuration is invalid.
    """
    logger.info("Loading model evaluation config", config_path=str(config_path))

    try:
        config = ModelEvaluationConfig.from_yaml(config_path, logger)
        logger.info("Model evaluation configuration loaded successfully")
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
def model_evaluation_step(
    model: Any,
    x_test: np.ndarray,
    y_test: np.ndarray,
    model_name: str,
    config: ModelEvaluationConfig,
) -> Tuple[
    Annotated[Dict[str, Any], "evaluation_results"],
    Annotated[np.ndarray, "predictions"],
    Annotated[bool, "thresholds_passed"],
]:
    """Evaluate model performance with comprehensive metrics and analysis.

    This step performs complete model evaluation:
    1. Generates predictions on test set using fitted model artifact
    2. Computes evaluation metrics (R², MAE, RMSE)
    3. Analyzes residuals and outliers
    4. Performs segment analysis (low/medium/high score ranges)
    5. Checks against acceptance thresholds
    6. Returns evaluation results, predictions, and threshold status as artifacts

    ZenML automatically serializes and stores all returned artifacts.

    Args:
        model: Fitted model instance from training step artifact.
        x_test: Test features array from feature engineering step.
        y_test: Test labels array from feature engineering step.
        model_name: Name of the model being evaluated.
        config: A validated ModelEvaluationConfig instance.

    Returns:
        Tuple of (evaluation_results, predictions, thresholds_passed) as ZenML artifacts.
    """
    logger.info(
        "Starting model evaluation step",
        model_name=model_name,
        test_samples=len(x_test),
        features=x_test.shape[1],
    )

    try:
        # Initialize evaluator
        evaluator = ModelEvaluation(config=config, logger=logger)

        # Perform complete evaluation
        logger.info("Performing model evaluation")
        evaluation_results, y_pred = evaluator.evaluate_model(
            model=model,
            x_test=x_test,
            y_test=y_test,
            model_name=model_name,
        )

        # Log key metrics
        metrics = evaluation_results["metrics"]
        logger.info(
            "Evaluation metrics computed",
            r2_score=metrics.get("r2_score"),
            mae=metrics.get("mean_absolute_error"),
            rmse=metrics.get("root_mean_squared_error"),
        )

        # Log residual analysis
        residuals = evaluation_results["residual_analysis"]
        logger.info(
            "Residual analysis",
            mean=residuals["mean"],
            std=residuals["std"],
            outliers=residuals["outlier_count"],
            outlier_pct=residuals["outlier_percentage"],
        )

        # Log segment analysis
        segments = evaluation_results["segment_analysis"]
        for segment_name, segment_metrics in segments.items():
            logger.info(
                "Segment performance",
                segment=segment_name,
                samples=segment_metrics["sample_count"],
                r2=segment_metrics["r2_score"],
                mae=segment_metrics["mae"],
            )

        # Log threshold checks
        threshold_checks = evaluation_results["threshold_checks"]
        thresholds_passed = evaluation_results["all_thresholds_passed"]
        logger.info(
            "Threshold checks",
            all_passed=thresholds_passed,
            checks=threshold_checks,
        )

        logger.info(
            "Model evaluation step completed",
            model_name=model_name,
            thresholds_passed=thresholds_passed,
        )

        # ZenML automatically handles artifact storage
        return evaluation_results, y_pred, thresholds_passed

    except ValueError as exc:
        logger.error("Model evaluation failed: validation error", error=str(exc))
        raise
    except Exception as exc:
        logger.error("Model evaluation failed: unexpected error", error=str(exc))
        raise


@step
def save_evaluation_report_step(
    evaluation_results: Dict[str, Any],
    predictions: np.ndarray,
    y_test: np.ndarray,
    model_name: str,
    config: ModelEvaluationConfig,
) -> Tuple[
    Annotated[Path, "evaluation_report_path"],
    Annotated[Path, "predictions_path"],
]:
    """Save evaluation results and predictions to files for human readability.

    This step provides convenient JSON and CSV exports of evaluation artifacts.
    The results and predictions are already stored as ZenML artifacts;
    this creates additional human-readable files.

    Args:
        evaluation_results: Evaluation results dictionary from evaluation step.
        predictions: Predictions array from evaluation step.
        y_test: True test labels from feature engineering step.
        model_name: Name of the model.
        config: Model evaluation configuration with output settings.

    Returns:
        Tuple of (evaluation_report_path, predictions_path).
    """
    logger.info("Saving evaluation artifacts", model_name=model_name)

    try:
        # Initialize evaluator for save methods
        evaluator = ModelEvaluation(config=config, logger=logger)

        # Save evaluation report
        logger.info("Saving evaluation report")
        report_path = evaluator.save_evaluation_report(evaluation_results, model_name)

        # Save predictions
        logger.info("Saving predictions")
        predictions_path = evaluator.save_predictions(y_test, predictions, model_name)

        logger.info(
            "Evaluation artifacts saved",
            report_path=str(report_path),
            predictions_path=str(predictions_path),
        )

        return report_path, predictions_path

    except Exception as exc:
        logger.error("Failed to save evaluation artifacts", error=str(exc))
        raise


__all__ = [
    "model_evaluation_config_step",
    "model_evaluation_step",
    "save_evaluation_report_step",
]

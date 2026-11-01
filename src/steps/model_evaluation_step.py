"""ZenML step for model evaluation, metrics computation, and performance analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import numpy as np
from zenml import step

from components.model_evaluation import ModelEvaluation
from utils.logger import get_logger

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "model_evaluation_config.yaml"
logger = get_logger()


@step
def model_evaluation_step(
    model_path: Path,
    x_test_path: Path,
    y_test_path: Path,
    model_name: str,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
) -> tuple[
    Annotated[Path, "evaluation_report_path"],
    Annotated[Path, "predictions_path"],
    Annotated[bool, "thresholds_passed"],
]:
    """Evaluate model performance with comprehensive metrics and analysis.

    This step performs complete model evaluation:
    1. Loads the trained model and test data
    2. Generates predictions on test set
    3. Computes evaluation metrics (R², MAE, RMSE)
    4. Analyzes residuals and outliers
    5. Performs segment analysis (low/medium/high score ranges)
    6. Checks against acceptance thresholds
    7. Saves predictions and evaluation report

    Args:
        model_path: Path to the saved model file.
        x_test_path: Path to test features numpy array.
        y_test_path: Path to test labels numpy array.
        model_name: Name of the model being evaluated.
        config_path: Path to the YAML configuration file for evaluation.

    Returns:
        Tuple of (evaluation_report_path, predictions_path, thresholds_passed).
    """

    logger.info(
        "Starting model evaluation step",
        model_name=model_name,
        model_path=str(model_path),
        config_path=str(config_path),
    )

    try:
        # Load test data
        logger.info("Loading test data")
        x_test = np.load(x_test_path)
        y_test = np.load(y_test_path)
        logger.info(
            "Test data loaded", samples=len(x_test), features=x_test.shape[1]
        )

        # Initialize evaluator
        evaluator = ModelEvaluation(config_path=config_path)

        # Perform complete evaluation
        logger.info("Performing model evaluation")
        evaluation_results = evaluator.evaluate_model(
            model_path=model_path,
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

        # Save predictions
        logger.info("Saving predictions")
        from utils.utils import load_object

        model = load_object(model_path)
        y_pred = model.predict(x_test)
        predictions_path = evaluator.save_predictions(y_test, y_pred, model_name)

        # Save evaluation report
        logger.info("Saving evaluation report")
        report_path = evaluator.save_evaluation_report(
            evaluation_results, model_name
        )

        logger.info(
            "Model evaluation step completed",
            model_name=model_name,
            thresholds_passed=thresholds_passed,
            report_path=str(report_path),
        )

        return report_path, predictions_path, thresholds_passed

    except FileNotFoundError as exc:
        logger.error("Model evaluation failed: file not found", error=str(exc))
        raise
    except ValueError as exc:
        logger.error("Model evaluation failed: validation error", error=str(exc))
        raise
    except Exception as exc:
        logger.error("Model evaluation failed: unexpected error", error=str(exc))
        raise


__all__ = ["model_evaluation_step"]

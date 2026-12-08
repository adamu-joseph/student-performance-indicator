"""Model evaluation, metrics computation, and performance analysis."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


@dataclass(frozen=True)
class ModelEvaluationConfig:
    """Configuration for model evaluation and analysis."""

    output_dir: Path
    generate_plots: bool
    save_predictions: bool
    metrics: tuple[str, ...]
    thresholds: dict[str, float]
    residual_analysis: dict[str, Any]

    required: ClassVar[frozenset[str]] = frozenset({"output_dir", "metrics"})
    logger: ClassVar[logging.Logger | None] = None

    @classmethod
    def from_yaml(
        cls, config_path: Path | str, logger: logging.Logger
    ) -> ModelEvaluationConfig:
        """Load and validate evaluation settings from YAML.

        Args:
            config_path: Path to the YAML configuration file.
            logger: Logger instance to use for logging.

        Returns:
            A validated ModelEvaluationConfig instance.
        """
        # Initialize class logger if not already done
        if cls.logger is None:
            cls.logger = logger

        cls.logger.info("Loading model evaluation configuration", path=str(config_path))

        path = Path(config_path)
        if not path.exists():
            cls.logger.error("Evaluation config not found", path=str(path))
            raise FileNotFoundError(f"Evaluation config not found: {path}")

        try:
            with path.open("r", encoding="utf-8") as config_file:
                raw = yaml.safe_load(config_file) or {}
        except yaml.YAMLError as error:
            cls.logger.error("Failed to parse evaluation YAML", path=str(path))
            raise ValueError(f"Invalid evaluation YAML: {path}") from error

        config = raw.get("config", {})
        metrics = raw.get("metrics", [])
        thresholds = raw.get("thresholds", {})
        residual_analysis = raw.get("residual_analysis", {})

        if not isinstance(config, dict):
            raise ValueError("Evaluation config must be a mapping")

        missing = cls.required.difference(config)
        if missing:
            cls.logger.error("Missing evaluation config keys", missing=sorted(missing))
            raise ValueError(f"Missing evaluation config keys: {sorted(missing)}")

        cls.logger.info("Model evaluation configuration loaded successfully")

        return cls(
            output_dir=_resolve_path(config["output_dir"]),
            generate_plots=bool(config.get("generate_plots", True)),
            save_predictions=bool(config.get("save_predictions", True)),
            metrics=tuple(metrics),
            thresholds=thresholds,
            residual_analysis=residual_analysis,
        )


def _resolve_path(value: str | Path) -> Path:
    """Resolve relative configuration paths from the project root."""
    from pathlib import Path as P

    path = P(value)
    if path.is_absolute():
        return path
    # Return path as-is if relative - will be resolved by caller
    return path


class ModelEvaluation:
    """Evaluate model performance with comprehensive metrics and analysis."""

    def __init__(self, config: ModelEvaluationConfig, logger: logging.Logger) -> None:
        """Initialize model evaluation with the provided configuration.

        Args:
            config: A validated ModelEvaluationConfig instance.
            logger: Logger instance to use for logging.
        """
        self.config = config
        self.logger = logger

    def _calculate_single_metric(
        self, metric_name: str, y_true: np.ndarray, y_pred: np.ndarray
    ) -> float:
        """Calculate a single evaluation metric.

        Args:
            metric_name: Name of the metric to compute.
            y_true: True target values.
            y_pred: Predicted target values.

        Returns:
            Computed metric value.
        """
        if metric_name == "r2_score":
            return float(r2_score(y_true, y_pred))
        elif metric_name == "mean_absolute_error":
            return float(mean_absolute_error(y_true, y_pred))
        elif metric_name == "root_mean_squared_error":
            mse = mean_squared_error(y_true, y_pred)
            return float(np.sqrt(mse))
        else:
            self.logger.warning("Unknown metric", metric_name=metric_name)
            return 0.0

    def compute_metrics(
        self, y_true: np.ndarray, y_pred: np.ndarray
    ) -> dict[str, float]:
        """Compute all configured evaluation metrics.

        Args:
            y_true: True target values.
            y_pred: Predicted target values.

        Returns:
            Dictionary mapping metric names to computed values.
        """
        self.logger.info(
            "Computing evaluation metrics", metric_count=len(self.config.metrics)
        )
        metrics = {}

        try:
            for metric_name in self.config.metrics:
                value = self._calculate_single_metric(metric_name, y_true, y_pred)
                metrics[metric_name] = value
                self.logger.debug("Metric computed", metric=metric_name, value=value)

            self.logger.info("All metrics computed successfully")
            return metrics

        except Exception as exc:
            self.logger.error("Metric computation failed", error=str(exc))
            raise

    def analyze_residuals(
        self, y_true: np.ndarray, y_pred: np.ndarray
    ) -> dict[str, Any]:
        """Perform residual analysis and compute diagnostic statistics.

        Args:
            y_true: True target values.
            y_pred: Predicted target values.

        Returns:
            Dictionary containing residual analysis results.
        """

        residuals = y_true - y_pred

        analysis = {
            "mean": float(np.mean(residuals)),
            "std": float(np.std(residuals)),
            "min": float(np.min(residuals)),
            "max": float(np.max(residuals)),
            "median": float(np.median(residuals)),
            "q25": float(np.percentile(residuals, 25)),
            "q75": float(np.percentile(residuals, 75)),
        }

        # Outlier detection
        threshold = self.config.residual_analysis.get("outlier_threshold", 3.0)
        outliers = np.abs(residuals) > (threshold * analysis["std"])
        analysis["outlier_count"] = int(np.sum(outliers))
        analysis["outlier_percentage"] = float(
            (analysis["outlier_count"] / len(residuals)) * 100
        )

        self.logger.info(
            "Residual analysis complete",
            mean=analysis["mean"],
            std=analysis["std"],
            outliers=analysis["outlier_count"],
        )

        return analysis

    def segment_analysis(
        self, y_true: np.ndarray, y_pred: np.ndarray
    ) -> dict[str, dict[str, float]]:
        """Analyze model performance across different score ranges.

        Args:
            y_true: True target values.
            y_pred: Predicted target values.

        Returns:
            Dictionary mapping segment names to their metrics.
        """

        segments = self.config.residual_analysis.get("segment_ranges", {})
        results = {}

        for segment_name, (low, high) in segments.items():
            mask = (y_true >= low) & (y_true < high)
            if np.sum(mask) == 0:
                self.logger.warning(
                    "No samples in segment", segment=segment_name, range=(low, high)
                )
                continue

            segment_true = y_true[mask]
            segment_pred = y_pred[mask]

            segment_metrics = {
                "sample_count": int(np.sum(mask)),
                "r2_score": float(r2_score(segment_true, segment_pred)),
                "mae": float(mean_absolute_error(segment_true, segment_pred)),
                "rmse": float(np.sqrt(mean_squared_error(segment_true, segment_pred))),
            }

            results[segment_name] = segment_metrics
            self.logger.info(
                "Segment analysis",
                segment=segment_name,
                samples=segment_metrics["sample_count"],
                r2=segment_metrics["r2_score"],
            )

        return results

    def check_thresholds(self, metrics: dict[str, float]) -> dict[str, bool]:
        """Check if computed metrics meet acceptance thresholds.

        Args:
            metrics: Computed evaluation metrics.

        Returns:
            Dictionary mapping checks to pass/fail status.
        """

        checks = {}

        if "min_r2_score" in self.config.thresholds:
            threshold = self.config.thresholds["min_r2_score"]
            actual = metrics.get("r2_score", 0.0)
            checks["r2_score"] = actual >= threshold
            self.logger.info(
                "R² threshold check",
                passed=checks["r2_score"],
                threshold=threshold,
                actual=actual,
            )

        if "max_mae" in self.config.thresholds:
            threshold = self.config.thresholds["max_mae"]
            actual = metrics.get("mean_absolute_error", float("inf"))
            checks["mae"] = actual <= threshold
            self.logger.info(
                "MAE threshold check",
                passed=checks["mae"],
                threshold=threshold,
                actual=actual,
            )

        if "max_rmse" in self.config.thresholds:
            threshold = self.config.thresholds["max_rmse"]
            actual = metrics.get("root_mean_squared_error", float("inf"))
            checks["rmse"] = actual <= threshold
            self.logger.info(
                "RMSE threshold check",
                passed=checks["rmse"],
                threshold=threshold,
                actual=actual,
            )

        return checks

    def _generate_predictions(self, model: Any, x_test: np.ndarray) -> np.ndarray:
        """Generate predictions using the fitted model.

        Args:
            model: Fitted model instance.
            x_test: Test features.

        Returns:
            Array of predictions.
        """
        self.logger.info(
            "Generating predictions for evaluation",
            model_type=type(model).__name__,
            sample_count=len(x_test),
        )

        try:
            predictions: np.ndarray = model.predict(x_test)
            self.logger.info("Predictions generated successfully")
            return predictions
        except Exception as exc:
            self.logger.error("Prediction generation failed", error=str(exc))
            raise

    def evaluate_model(
        self,
        model: Any,
        x_test: np.ndarray,
        y_test: np.ndarray,
        model_name: str,
    ) -> tuple[dict[str, Any], np.ndarray]:
        """Complete model evaluation with metrics, residuals, and segments.

        Orchestrates the complete evaluation pipeline:
        1. Generate predictions using fitted model
        2. Compute evaluation metrics
        3. Analyze residuals
        4. Perform segment analysis
        5. Check threshold compliance

        Args:
            model: Fitted model instance (from training step artifact).
            x_test: Test features.
            y_test: Test labels.
            model_name: Name of the model being evaluated.

        Returns:
            Tuple of (evaluation_results_dict, predictions_array).
        """
        self.logger.info("Starting model evaluation", model_name=model_name)

        # Generate predictions
        y_pred = self._generate_predictions(model, x_test)
        self.logger.info("Predictions generated", sample_count=len(y_pred))

        # Compute metrics
        metrics = self.compute_metrics(y_test, y_pred)

        # Residual analysis
        residuals = self.analyze_residuals(y_test, y_pred)

        # Segment analysis
        segments = self.segment_analysis(y_test, y_pred)

        # Threshold checks
        threshold_checks = self.check_thresholds(metrics)
        all_passed = all(threshold_checks.values())

        # Compile results
        results = {
            "model_name": model_name,
            "metrics": metrics,
            "residual_analysis": residuals,
            "segment_analysis": segments,
            "threshold_checks": threshold_checks,
            "all_thresholds_passed": all_passed,
        }

        self.logger.info(
            "Model evaluation complete",
            model_name=model_name,
            thresholds_passed=all_passed,
        )

        return results, y_pred

    def save_predictions(
        self, y_true: np.ndarray, y_pred: np.ndarray, model_name: str
    ) -> Path:
        """Save true vs predicted values to CSV.

        Args:
            y_true: True target values.
            y_pred: Predicted target values.
            model_name: Name of the model.

        Returns:
            Path to the saved predictions file.
        """

        if not self.config.save_predictions:
            self.logger.info("Prediction saving disabled")
            return Path()

        self.logger.info("Saving predictions to CSV", model_name=model_name)

        try:
            self.config.output_dir.mkdir(parents=True, exist_ok=True)
            predictions_path = (
                self.config.output_dir / f"{model_name.lower()}_predictions.csv"
            )

            df = pd.DataFrame(
                {
                    "true_value": y_true,
                    "predicted_value": y_pred,
                    "residual": y_true - y_pred,
                    "absolute_error": np.abs(y_true - y_pred),
                }
            )

            df.to_csv(predictions_path, index=False)
            self.logger.info(
                "Predictions saved successfully", path=str(predictions_path)
            )
            return predictions_path

        except Exception as exc:
            self.logger.error("Failed to save predictions", error=str(exc))
            raise

    def save_evaluation_report(self, results: dict[str, Any], model_name: str) -> Path:
        """Save evaluation results to JSON report.

        Args:
            results: Complete evaluation results.
            model_name: Name of the model.

        Returns:
            Path to the saved report file.
        """
        self.logger.info("Saving evaluation report", model_name=model_name)

        try:
            self.config.output_dir.mkdir(parents=True, exist_ok=True)
            report_path = (
                self.config.output_dir / f"{model_name.lower()}_evaluation.json"
            )

            report_path.write_text(
                json.dumps(results, indent=2, default=str), encoding="utf-8"
            )
            self.logger.info(
                "Evaluation report saved successfully", path=str(report_path)
            )
            return report_path

        except Exception as exc:
            self.logger.error("Failed to save evaluation report", error=str(exc))
            raise


__all__ = ["ModelEvaluationConfig", "ModelEvaluation"]

"""ZenML step for data validation, schema checks, and quality assurance."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import pandas as pd
from zenml import step

from components.data_validation import DataValidation
from utils.logger import get_logger

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "data_validation_config.yaml"
logger = get_logger()


@step
def data_validation_step(
    dataset_path: Path,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
) -> Annotated[Path, "validation_report_path"]:
    """Validate dataset schema, quality, and constraints before processing.

    This step performs comprehensive data quality checks:
    1. Row count validation (minimum threshold)
    2. Schema validation (expected columns and data types)
    3. Missing value checks (percentage thresholds)
    4. Numeric range validation (min/max bounds)
    5. Categorical value validation (expected categories)
    6. Target column validation (existence, completeness, numeric type)

    The step generates a detailed JSON report and raises an exception
    if any critical validation check fails.

    Args:
        dataset_path: Path to the versioned dataset CSV from ingestion step.
        config_path: Path to the YAML configuration file for validation rules.

    Returns:
        Path to the validation report JSON file.

    Raises:
        ValueError: If any validation check fails.
    """

    logger.info(
        "Starting data validation step",
        dataset_path=str(dataset_path),
        config_path=str(config_path),
    )

    try:
        # Initialize the data validation component
        validator = DataValidation(config_path=config_path)

        # Load the dataset
        logger.info("Loading dataset for validation", path=str(dataset_path))
        data = pd.read_csv(dataset_path)
        logger.info(
            "Dataset loaded",
            row_count=len(data),
            column_count=len(data.columns),
        )

        # Run all validation checks
        logger.info("Running validation checks")
        validation_report = validator.validate(data)

        # Log validation results
        passed = validation_report.get("passed", False)
        logger.info(
            "Validation checks complete",
            status="passed" if passed else "failed",
            row_count=validation_report.get("row_count", {}).get("row_count", 0),
        )

        # Save validation report
        logger.info("Saving validation report")
        report_path = validator.save_report(validation_report)

        # Raise error if validation failed
        if not passed:
            failed_checks = [
                check_name
                for check_name, result in validation_report.items()
                if isinstance(result, dict)
                and not result.get("passed", True)
                and check_name != "passed"
            ]
            logger.error(
                "Data validation failed",
                failed_checks=failed_checks,
                report_path=str(report_path),
            )
            raise ValueError(
                f"Data validation failed. Failed checks: {failed_checks}. "
                f"See report at: {report_path}"
            )

        logger.info(
            "Data validation step completed successfully",
            report_path=str(report_path),
        )
        return report_path

    except FileNotFoundError as exc:
        logger.error("Data validation failed: file not found", error=str(exc))
        raise
    except ValueError as exc:
        logger.error("Data validation failed: validation error", error=str(exc))
        raise
    except Exception as exc:
        logger.error("Data validation failed: unexpected error", error=str(exc))
        raise


__all__ = ["data_validation_step"]

"""ZenML steps for data validation, schema checks, and quality assurance."""



import json
from pathlib import Path
from typing import Dict, Optional, Tuple, Union, Annotated, Any

import pandas as pd
from zenml import step

from components import DataValidation, DataValidationConfig
from utils.logger import get_logger

PROJECT_ROOT = Path(__file__).resolve().parents[2]
logger = get_logger()


@step
def data_validation_config_step(
    config_path: Union[str, Path],
) -> Annotated[DataValidationConfig, "validation_config"]:
    """Load and validate the data validation configuration.

    Args:
        config_path: Path to the YAML configuration file for validation rules.

    Returns:
        A validated DataValidationConfig instance.

    Raises:
        FileNotFoundError: If configuration file is not found.
        ValueError: If configuration is invalid.
    """
    logger.info("Loading data validation config", config_path=str(config_path))

    try:
        config = DataValidationConfig.from_yaml(config_path, logger)
        logger.info("Data validation configuration loaded successfully")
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
def data_validation_check_step(
    config: DataValidationConfig,
    data: pd.DataFrame,
) -> Tuple[
    Annotated[str, "output_dir"],
    Annotated[Dict[str, Any], "validation_report"],
]:
    """Run comprehensive data quality checks and return validation report.

    This step performs validation checks:
    1. Row count validation (minimum threshold)
    2. Schema validation (expected columns and data types)
    3. Missing value checks (percentage thresholds)
    4. Numeric range validation (min/max bounds)
    5. Categorical value validation (expected categories)
    6. Target column validation (existence, completeness, numeric type)

    The validation report is automatically stored as a ZenML artifact.

    Args:
        config: A validated DataValidationConfig instance.
        data: The dataset to validate (from ingestion step).

    Returns:
        Validation report dict with check results and overall pass/fail status.

    Raises:
        ValueError: If any critical validation check fails.
    """
    logger.info(
        "Starting data validation checks",
        row_count=len(data),
        column_count=len(data.columns),
    )

    try:
        # Initialize validator and run checks
        validator = DataValidation(config, logger)
        output_dir, validation_report = validator.validate(data)

        # Log validation results
        passed = validation_report.get("passed", False)
        logger.info(
            "Validation checks complete",
            status="passed" if passed else "failed",
            row_count=validation_report.get("row_count", {}).get("row_count", 0),
        )

        # Raise error if validation failed
        if not passed:
            failed_checks = [
                check_name
                for check_name, result in validation_report.items()
                if isinstance(result, dict)
                and not result.get("passed", True)
                and check_name != "passed"
            ]
            logger.error("Data validation failed", failed_checks=failed_checks)
            raise ValueError(f"Data validation failed. Failed checks: {failed_checks}")

        logger.info("Data validation passed successfully")
        return output_dir, validation_report

    except ValueError as exc:
        logger.error("Validation failed", error=str(exc))
        raise
    except Exception as exc:
        logger.error("Validation failed: unexpected error", error=str(exc))
        raise


@step
def save_validation_report_step(
    validation_report: Dict[str, Any],
    output_dir: Optional[Union[str, Path]] = None,
) -> Annotated[Path, "report_path"]:
    """Save validation report to JSON file for human readability.

    The report dict is already stored as a ZenML artifact. This step
    optionally saves a formatted JSON file for easier inspection.

    Args:
        validation_report: The validation report from validation checks.
        output_dir: Optional directory to save the report. Defaults to artifacts/reports/validation.

    Returns:
        Path to the saved JSON report file.
    """
    logger.info("Saving validation report to JSON")

    try:
        # Resolve output directory
        if output_dir is None:
            output_dir = PROJECT_ROOT / "artifacts" / "reports" / "validation"
        else:
            output_dir = Path(output_dir)

        output_dir.mkdir(parents=True, exist_ok=True)
        report_path = output_dir / "validation_report.json"

        # Save report as formatted JSON
        report_path.write_text(
            json.dumps(validation_report, indent=2, default=str), encoding="utf-8"
        )

        logger.info("Validation report saved", path=str(report_path))
        return report_path

    except Exception as exc:
        logger.error("Failed to save validation report", error=str(exc))
        raise


__all__ = [
    "data_validation_config_step",
    "data_validation_check_step",
    "save_validation_report_step",
]

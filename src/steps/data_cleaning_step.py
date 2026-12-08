"""ZenML steps for data cleaning operations including missing value handling and outlier treatment."""

import json
from pathlib import Path
from typing import Annotated, Any, Dict, Optional, Tuple, Union

import pandas as pd
from zenml import step

from components import DataCleaning, DataCleaningConfig
from utils.logger import get_logger

PROJECT_ROOT = Path(__file__).resolve().parents[2]
logger = get_logger()


@step
def data_cleaning_config_step(
    config_path: Optional[Union[str, Path]] = None,
) -> Annotated[DataCleaningConfig, "cleaning_config"]:
    """Load and validate the data cleaning configuration.

    Args:
        config_path: Path to the YAML configuration file for cleaning rules.
                     If None, uses default config path.

    Returns:
        A validated DataCleaningConfig instance.

    Raises:
        FileNotFoundError: If configuration file is not found.
        ValueError: If configuration is invalid.
    """
    if config_path is None:
        config_path = PROJECT_ROOT / "config" / "data_cleaning_config.yaml"

    logger.info("Loading data cleaning config", config_path=str(config_path))

    try:
        config = DataCleaningConfig.from_yaml(config_path, logger)
        logger.info(
            "Data cleaning configuration loaded successfully",
            numeric_strategy=config.numeric_strategy,
            categorical_strategy=config.categorical_strategy,
            outlier_method=config.outlier_method,
        )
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
def data_cleaning_step(
    config: DataCleaningConfig,
    data: pd.DataFrame,
) -> Tuple[
    Annotated[pd.DataFrame, "cleaned_data"],
    Annotated[Dict[str, Any], "cleaning_report"],
]:
    """Run comprehensive data cleaning operations and return cleaned data with report.

    This step performs cleaning operations in the following order:
    1. Missing value imputation (median for numeric, mode for categorical)
    2. Duplicate removal
    3. Outlier handling (IQR-based capping or removal)
    4. Data type corrections

    Both the cleaned DataFrame and cleaning report are automatically stored
    as ZenML artifacts.

    Args:
        config: A validated DataCleaningConfig instance.
        data: The dataset to clean (from validation step).

    Returns:
        Tuple of:
        - Cleaned DataFrame ready for feature engineering
        - Cleaning report dict with statistics from all operations

    Raises:
        ValueError: If cleaning results in insufficient data.
    """
    logger.info(
        "Starting data cleaning operations",
        original_rows=len(data),
        original_columns=len(data.columns),
    )

    try:
        # Initialize cleaner and run all operations
        cleaner = DataCleaning(config, logger)
        cleaned_data, cleaning_report = cleaner.clean(data)

        # Log cleaning results
        logger.info(
            "Cleaning operations complete",
            original_rows=cleaning_report["original_shape"][0],
            cleaned_rows=cleaning_report["cleaned_shape"][0],
            rows_removed=cleaning_report["rows_removed"],
            summary=cleaning_report["cleaning_summary"],
        )

        # Validate post-cleaning data meets minimum requirements
        if not cleaning_report["post_validation"]["meets_minimum_threshold"]:
            min_required = config.minimum_rows_retained
            actual_rows = cleaned_data.shape[0]
            logger.error(
                "Insufficient data after cleaning",
                minimum_required=min_required,
                actual_rows=actual_rows,
            )
            raise ValueError(
                f"Cleaning resulted in insufficient data. "
                f"Required: {min_required}, Actual: {actual_rows}"
            )

        logger.info("Data cleaning passed successfully")
        return cleaned_data, cleaning_report

    except ValueError as exc:
        logger.error("Cleaning failed", error=str(exc))
        raise
    except Exception as exc:
        logger.error("Cleaning failed: unexpected error", error=str(exc))
        raise


@step
def save_cleaning_report_step(
    cleaning_report: Dict[str, Any],
    output_dir: Optional[Union[str, Path]] = None,
) -> Annotated[Path, "report_path"]:
    """Save cleaning report to JSON file for human readability.

    The report dict is already stored as a ZenML artifact. This step
    optionally saves a formatted JSON file for easier inspection.

    Args:
        cleaning_report: The cleaning report from cleaning operations.
        output_dir: Optional directory to save the report.
                   If None, uses the output_dir from the report.

    Returns:
        Path to the saved JSON report file.
    """
    logger.info("Saving cleaning report to JSON")

    try:
        # Resolve output directory
        if output_dir is None:
            output_dir = cleaning_report.get("output_dir", "artifacts/reports/cleaning")

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        report_path = output_dir / "cleaning_report.json"

        # Save report as formatted JSON
        report_path.write_text(
            json.dumps(cleaning_report, indent=2, default=str), encoding="utf-8"
        )

        logger.info("Cleaning report saved", path=str(report_path))
        return report_path

    except Exception as exc:
        logger.error("Failed to save cleaning report", error=str(exc))
        raise


__all__ = [
    "data_cleaning_config_step",
    "data_cleaning_step",
    "save_cleaning_report_step",
]

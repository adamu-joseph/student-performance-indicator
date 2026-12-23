"""ZenML step for data ingestion, cleaning, and versioned dataset creation."""

from pathlib import Path
from typing import Annotated, Any

import pandas as pd
from zenml import step

from student_perform.components import DataIngestion, DataIngestionConfig
from student_perform.utils.logger import get_logger

logger = get_logger()


@step
def data_ingestion_config_step(config_path: str | Path) -> DataIngestionConfig:
    """Acquire the configuration file, validate and return its values

    This step orchestrates the whole process of acquiring the configuration from file:
    1. validates the config path
    2. Loads the validated config path
    3. Get its required values
    4. Validates the required values

    Returns:
        the required values
    """

    logger.info("Acquiring data ingestion config", config_path=str(config_path))

    data_ingestion_config = DataIngestionConfig.from_yaml(config_path, logger)

    return data_ingestion_config


@step
def data_acquisition_step(
    config: DataIngestionConfig,
) -> tuple[
    Annotated[DataIngestion, "ingestion_object"], Annotated[pd.DataFrame, "raw_data"]
]:
    """Acquire and return raw data with ingestion object.

    This step orchestrates the data acquisition:
    1. Acquires raw data from local device
    2. Returns both the ingestion object and raw DataFrame

    Args:
        config: Data ingestion configuration object.

    Returns:
        Tuple of (DataIngestion object, raw DataFrame).
    """

    logger.info("Starting data ingestion step")

    try:
        # Initialize the data ingestion component
        ingestion = DataIngestion(config, logger)

        # Acquire raw data
        logger.info("Acquiring raw dataset")
        raw_data = ingestion.acquire_data()
        logger.info("Raw dataset acquired", row_count=len(raw_data))

    except FileNotFoundError as exc:
        logger.error("Data ingestion failed: file not found", error=str(exc))
        raise
    except ValueError as exc:
        logger.error("Data ingestion failed: validation error", error=str(exc))
        raise
    except Exception as exc:
        logger.error("Data ingestion failed: unexpected error", error=str(exc))
        raise

    return ingestion, raw_data


@step
def collect_metadata_step(
    ingestion_object: DataIngestion,
) -> Annotated[dict[str, Any], "metadata"]:

    try:
        # Collect dataset metadata
        metadata: dict[str, Any] = ingestion_object.collect_metadata()

    except Exception as exc:
        logger.error("Metadata collection failed: unexpected error", error=str(exc))
        raise

    return metadata

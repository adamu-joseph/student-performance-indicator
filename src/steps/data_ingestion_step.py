"""ZenML step for data ingestion, cleaning, and versioned dataset creation."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import pandas as pd
from zenml import step

from components.data_ingestion import DataIngestion
from utils.logger import get_logger

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "data_ingestion_config.yaml"
logger = get_logger()


@step
def data_ingestion_step(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
) -> Annotated[Path, "versioned_dataset_path"]:
    """Acquire, clean, and version the student performance dataset.

    This step orchestrates the complete data ingestion pipeline:
    1. Acquires raw data from local device or Kaggle
    2. Cleans and validates the dataset
    3. Saves a versioned artifact with metadata manifest

    Args:
        config_path: Path to the YAML configuration file for data ingestion.

    Returns:
        Path to the saved versioned dataset CSV file.
    """

    logger.info("Starting data ingestion step", config_path=str(config_path))

    try:
        # Initialize the data ingestion component
        ingestion = DataIngestion(config_path=config_path)

        # Acquire raw data
        logger.info("Acquiring raw dataset")
        raw_data = ingestion.acquire_data()
        logger.info("Raw dataset acquired", row_count=len(raw_data))

        # Clean and label the data
        logger.info("Cleaning and labeling dataset")
        cleaned_data = ingestion.clean_and_label(raw_data)
        logger.info(
            "Dataset cleaned",
            row_count=len(cleaned_data),
            column_count=len(cleaned_data.columns),
        )

        # Save versioned dataset
        logger.info("Saving versioned dataset")
        output_path = ingestion.save_versioned_dataset(cleaned_data)
        logger.info("Data ingestion step completed", output_path=str(output_path))

        return output_path

    except FileNotFoundError as exc:
        logger.error("Data ingestion failed: file not found", error=str(exc))
        raise
    except ValueError as exc:
        logger.error("Data ingestion failed: validation error", error=str(exc))
        raise
    except Exception as exc:
        logger.error("Data ingestion failed: unexpected error", error=str(exc))
        raise


__all__ = ["data_ingestion_step"]

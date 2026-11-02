"""ZenML step for data ingestion, cleaning, and versioned dataset creation."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import pandas as pd
from zenml import step

from components import DataIngestionConfig, DataIngestion
from utils.logger import get_logger

logger = get_logger()

@step
def data_ingestion_config_step(config_path: str | Path):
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

    data_ingestion_config = DataIngestionConfig.from_yaml(config_path)

    return data_ingestion_config

@step
def data_acquisition_step(config: DataIngestionConfig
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
        ingestion = DataIngestion(config)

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
def data_cleaning_step(ingestion_object, raw_data: pd.DataFrame) -> Annotated[Path, "
versioned_dataset_path"]:
    """Clean and label the student performance dataset."""

    try:
        # Clean and label the data
        logger.info("Cleaning and labeling dataset")
        cleaned_data, shape = ingestion_object.clean_and_label(raw_data)
        logger.info(
            "Dataset cleaned",
            shape=shape,
        )

    except ValueError as exc:
        logger.error("Data cleaning failed: validation error", error=str(exc))
        raise
    
    except Exception as exc:
        logger.error("Data cleaning failed: unexpected error", error=str(exc))
        raise
    
    return cleaned_data, shape

@step
def collect_metadata_step(ingestion_object) -> dict:

    try:
        # Collect dataset metadata
        metadata = ingestion_object.collect_metadata()

    except Exception as exc:
        logger.error("Metadata collection failed: unexpected error", error=str(exc))
        raise
    
    return metadata

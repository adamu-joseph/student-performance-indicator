"""Data ingestion, cleaning, labeling, and dataset versioning."""

# Import required modules
from __future__ import annotations

import hashlib
import json
import re
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import pandas as pd
import requests
import yaml

from utils.logger import get_logger

PROJECT_ROOT = Path(__file__).resolve().parents[2]

logger = get_logger()

@dataclass(frozen=True)
class DataIngestionConfig:
    """Configuration required to acquire and version a dataset."""

    # Define variables
    source: str
    input_path: Path
    dataset_version: str
    request_timeout: int = 30
    supported_file_types: tuple[str, ...]
    target_column: str
    dtype_target: str

    required: ClassVar[frozenset[str]] = frozenset(
        {
            "source",
            "input_path",
            "dataset_version",
            "request_timeout",
            "supported_file_types",
            "target_column",
            "dtype_target"
        }
    )

    @classmethod
    def from_yaml(cls, config_path: Path | str) -> DataIngestionConfig:
        """Load and validate ingestion settings from from the config folder.

        "Args:
            config_path: Path to the YAML configuration file.

        Returns:
            An instance of DataIngestionConfig with validated settings.
        """

        path = Path(config_path)
        _validate_path(path)
        raw_config = _load_config(path)
        values = _get_required_values(raw_config)
        _validate_config_values(values, cls.required)

        source = str(values["source"]).lower().strip()

        return cls(
            source=source,
            input_path=_resolve_path(values["input_path"]),
            dataset_version=str(values["dataset_version"]),
            request_timeout=int(values.get("request_timeout", 30)),
            supported_file_types=tuple(
                str(ft).lower() for ft in values.get("supported_file_types", [])
            ),
            target_column=str(values["target_column"]),
            dtype_target=values["type"],
        )

    def _validate_path(path):
        # Validate path exists
        if not path.exists():
            logger.error("Data ingestion configuration file not found", path=str(path))
            raise FileNotFoundError(
                f"Data ingestion configuration file not found: {path}"
            )

    def _load_config(path):
        # Load the config file
        try:
            with path.open("r", encoding="utf-8") as config_file:
                raw_config: dict[str, Any] = yaml.safe_load(config_file) or {}
            return raw_config

        except yaml.YAMLError as error:
            logger.error(
                "Failed to parse data ingestion YAML configuration", path=str(path)
            )
            raise ValueError(f"Invalid data ingestion file.: {path}") from error
    
    def _get_required_values(raw_config):
        # Get the required values from the file
        try:
            values = raw_config.get("config")
            return values
        except KeyError as exc:
            logger.error(
                "Could not find required keys ['config'] in config file"
            )
            raise KeyError(
                "Could not find required keys ['config'] in config file"
            ) from exc
    
    def _validate_config_values(values, required):
        if not isinstance(values, dict):
            raise ValueError("Expected 'config' to be mappings")

        # confirm keys exists and validate type
        if not values:
            logger.error(
                "Empty values from 'config' key in the data ingestion configuration."
            )
            raise ValueError(
                "Empty values from 'config' key in the data ingestion configuration."
            )

        # validate data from the config file
        missing = required.difference(values)
        if missing:
            logger.error(
                "Missing data ingestion configuration values", missing=sorted(missing)
            )
            raise ValueError(
                f"Missing data ingestion configuration values: {sorted(missing)}"
            )

        source = str(values["source"]).lower().strip()
        if source not in {"device"}:
            raise ValueError(
                "Data ingestion source must be from 'device'"
            )

        input_path = str(values["input_path"]).strip()
        if not Path(input_path).exists():
            logger.error("Dataset input path does not exist", path=input_path)
            raise ValueError(f"Dataset input path does not exist: {input_path}")

        try:
            int(values["request_timeout"])
        except ValueError:
            logger.error("Request timeout value should be integer", request_timeout=values["request_timeout"])
            raise ValueError("Request timeout value should be integer")

        supported_types = tuple(
            str(file_type).lower() for file_type in values["supported_file_types"]
                )
        if not supported_types:
            raise ValueError("Supported types should not be empty")

        if not values["target_column"]:
            logger.error("Missing 'target_column' for data ingestion configuration")
            raise ValueError("Missing 'target_column' in data ingestion configuration")
        if not values["type"]:
            logger.error("Missing 'dtype_target' for data ingestion configuration")
            raise ValueError("Missing 'dtype_target' in data ingestion configuration")

def _resolve_path(value: str | Path) -> Path:
    """Resolve relative configuration paths from the project root."""

    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


class DataIngestion:
    """Acquire, prepare, and persist versioned student performance data."""

    def __init__(self, config: DataIngestionConfig):
        """Initialize DataIngestion with the provided configuration.

        Args:
            config: A validated DataIngestionConfig instance.
        """
        self.config = config

    def acquire_data(self) -> pd.DataFrame:
        """Get the dataset from device path

        Args: 
            config: validated configuration as a dict
            
        Returns:
            The acquired dataset as pd.Dataframe.
        """

        # Get the dataset from device
        if self.config.source == "device":
            input_path = self.config.input_path

            # confirm dataset file is a supported file type
            if input_path.suffix.lower() not in self.config.supported_file_types:
                logger.error(
                    f"Unsupported input file type: {input_path.suffix.lower()}"
                )
                raise ValueError(
                    f"Unsupported input file type: {input_path.suffix.lower()}"
                )

            # Load dataset into pandas dataframe
            logger.info("Loading dataset from device", input_path=str(input_path))
            return pd.read_csv(input_path)

    def clean_and_label(self, data: pd.DataFrame) -> pd.DataFrame:
        """Clean records by:

        1. Dropping rows where all fields are null
        2. Drops duplicate rows
        3. Drops rows where the target column is null

        Args:
            data: The raw dataset (pd.DataFrame) to clean and label.

        Returns:
            A cleaned and labeled pd.DataFrame."""

        cleaned = data.copy()
        cleaned.columns = [str(column).strip() for column in cleaned.columns]
        cleaned = cleaned.dropna(how="all").drop_duplicates().reset_index(drop=True)

        # Validate the target column and clean the data
        cleaned, shape = self._validate_target_column(cleaned)
        return cleaned, shape

    def _validate_target_column(self, cleaned: pd.DataFrame) -> tuple[pd.DataFrame, tuple[int, int]]:
        if self.config.target_column not in cleaned.columns:
            logger.error(f"Dataset must contain '{self.config.target_column}'")
            raise ValueError(f"Dataset must contain '{self.config.target_column}'")

        if isinstance(self.config.dtype_target, int):
            logger.info(
                f"Converting target column '{self.config.target_column}' to numeric values"
            )

            try:
                cleaned[self.config.target_column] = pd.to_numeric(
                    cleaned[self.config.target_column], errors="coerce"
                )
            except ValueError as exc:
                raise ValueError(
                    f"Target column '{self.config.target_column}' contains an unconvertable data field"
                ) from exc

        cleaned = cleaned.dropna(subset=[self.config.target_column]).copy()
        for column in cleaned.select_dtypes(include="object").columns:
            cleaned[column] = cleaned[column].astype(str).str.strip()

        if cleaned.empty:
            logger.error("Dataset contains no valid records after cleaning")
            raise ValueError("Dataset contains no valid records after cleaning")

        return cleaned, cleaned.shape

    def collect_metadata(self):
        source = self.config.source
        input_path = self.config.input_path
        dataset_version = self.config.dataset_version
        target = self.config.target_column
        target_type = self.config.dtype_target

        return {
            "source": source,
            "input_path": str(input_path),
            "dataset_version": dataset_version,
            "target_column": target,
            "dtype_target": target_type,
            } 

__all__ = ["DataIngestion", "DataIngestionConfig"]

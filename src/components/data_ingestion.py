"""Data ingestion, cleaning, labeling, and dataset versioning."""

# Import required modules
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import pandas as pd
import yaml

from utils.logger import get_logger

PROJECT_ROOT = Path(__file__).resolve().parents[2]

logger = get_logger()


@dataclass(frozen=True)
class DataIngestionConfig:
    """Configuration required to acquire and version a dataset."""

    # Define variables (fields without defaults must come first)
    source: str
    input_path: Path
    dataset_version: str
    supported_file_types: tuple[str, ...]
    target_column: str
    dtype_target: str
    request_timeout: int = 30

    required: ClassVar[frozenset[str]] = frozenset(
        {
            "source",
            "input_path",
            "dataset_version",
            "request_timeout",
            "supported_file_types",
            "target_column",
            "dtype_target",
        }
    )

    accepted_source = {"device"}

    @classmethod
    def from_yaml(cls, config_path: Path | str) -> DataIngestionConfig:
        """Load and validate ingestion settings from from the config folder.

        "Args:
            config_path: Path to the YAML configuration file.

        Returns:
            An instance of DataIngestionConfig with validated settings.
        """

        path = Path(config_path)
        cls._validate_config_path(path)
        raw_config = cls._load_config(path)
        values = cls._get_required_values(raw_config)
        cls._validate_config_values(values, cls.required)

        source = cls._validate_source(values)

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

    @staticmethod
    def _validate_config_path(path: Path) -> None:
        """Validate that the configuration path exists."""
        if not path.exists():
            logger.error("Data ingestion configuration file not found", path=str(path))
            raise FileNotFoundError(
                f"Data ingestion configuration file not found: {path}"
            )

    @staticmethod
    def _validate_source(values: dict[str, Any]) -> str:
        """Validate and return the data source."""
        source = str(values["source"]).lower().strip()
        accepted_source = {"device"}
        if source not in accepted_source:
            raise ValueError(f"Data ingestion source must be from {accepted_source}")
        return source

    @staticmethod
    def _load_config(path: Path) -> dict[str, Any]:
        """Load the YAML configuration file."""
        try:
            with path.open("r", encoding="utf-8") as config_file:
                raw_config: dict[str, Any] = yaml.safe_load(config_file) or {}
            return raw_config
        except yaml.YAMLError as error:
            logger.error(
                "Failed to parse data ingestion YAML configuration", path=str(path)
            )
            raise ValueError(f"Invalid data ingestion file.: {path}") from error

    @staticmethod
    def _get_required_values(raw_config: dict[str, Any]) -> dict[str, Any]:
        """Get the required values from the configuration."""
        try:
            values: Any = raw_config.get("config")
            if values is None:
                raise KeyError("'config' key not found in configuration")
            if not isinstance(values, dict):
                raise ValueError("'config' value must be a dictionary")
            return values
        except KeyError as exc:
            logger.error("Could not find required keys ['config'] in config file")
            raise KeyError(
                "Could not find required keys ['config'] in config file"
            ) from exc

    @staticmethod
    def _validate_config_values(
        values: dict[str, Any], required: frozenset[str]
    ) -> None:
        """Validate configuration values."""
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

        input_path = str(values["input_path"]).strip()
        if not Path(input_path).exists():
            logger.error("Dataset input path does not exist", path=input_path)
            raise ValueError(f"Dataset input path does not exist: {input_path}")

        try:
            int(values["request_timeout"])
        except ValueError as error:
            logger.error(
                "Request timeout value should be integer",
                request_timeout=values["request_timeout"],
            )
            raise ValueError("Request timeout value should be integer") from error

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

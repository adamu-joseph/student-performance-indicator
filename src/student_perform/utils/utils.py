"""Utility functions for serialization and common operations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import yaml

from student_perform.utils.logger import get_logger

logger = get_logger()

# Configuration file paths
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_INGESTION_CONFIG = PROJECT_ROOT / "config" / "data_ingestion_config.yaml"
DATA_VALIDATION_CONFIG = PROJECT_ROOT / "config" / "data_validation_config.yaml"
DATA_CLEANING_CONFIG = PROJECT_ROOT / "config" / "data_cleaning_config.yaml"
FEATURE_ENGINEERING_CONFIG = PROJECT_ROOT / "config" / "feature_engineering_config.yaml"
MODEL_TRAINING_CONFIG = PROJECT_ROOT / "config" / "model_training_config.yaml"
MODEL_EVALUATION_CONFIG = PROJECT_ROOT / "config" / "model_evaluation_config.yaml"
MODEL_PREDICTION_CONFIG = PROJECT_ROOT / "config" / "prediction_config.yaml"
MODEL_ARTIFACTS_PATH = PROJECT_ROOT / "artifacts" / "models"
ARTIFACTS_PATH = PROJECT_ROOT / "artifacts"


class ConfigUtils:
    """Shared helpers for loading component YAML configuration files."""

    @staticmethod
    def validate_config_path(
        path: Path,
        logger: Any,
        *,
        log_message: str,
        error_message: str,
    ) -> None:
        """Raise the component's existing error when its config path is missing."""
        if not path.exists():
            logger.error(log_message, path=str(path))
            raise FileNotFoundError(f"{error_message}: {path}")

    @staticmethod
    def load_yaml(
        path: Path,
        logger: Any,
        *,
        log_message: str,
        error_message: str,
    ) -> dict[str, Any]:
        """Load YAML while preserving component-specific logging and errors."""
        try:
            with path.open("r", encoding="utf-8") as config_file:
                return yaml.safe_load(config_file) or {}
        except yaml.YAMLError as error:
            logger.error(log_message, path=str(path))
            raise ValueError(f"{error_message}: {path}") from error


def save_object(file_path: Path | str, obj: Any) -> None:
    """Serialize a Python object to disk using pickle.

    Args:
        file_path: Path where the object should be saved.
        obj: The Python object to serialize.

    Raises:
        IOError: If the file cannot be written.
    """
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    try:
        with path.open("wb") as file:
            joblib.dump(obj, file)
        logger.info("Object saved successfully", path=str(path))
    except Exception as exc:
        logger.error("Failed to save object", path=str(path), error=str(exc))
        raise OSError(f"Failed to save object to {path}") from exc


def load_object(file_path: Path | str) -> Any:
    """Deserialize a Python object from disk using pickle.

    Args:
        file_path: Path to the serialized object file.

    Returns:
        The deserialized Python object.

    Raises:
        FileNotFoundError: If the file does not exist.
        IOError: If the file cannot be read or deserialized.
    """
    path = Path(file_path)

    if not path.exists():
        logger.error("Object file not found", path=str(path))
        raise FileNotFoundError(f"Object file not found: {path}")

    try:
        with path.open("rb") as file:
            obj = joblib.load(file)
        logger.info("Object loaded successfully", path=str(path))
        return obj
    except Exception as exc:
        logger.error("Failed to load object", path=str(path), error=str(exc))
        raise OSError(f"Failed to load object from {path}") from exc


__all__ = ["ConfigUtils", "save_object", "load_object"]

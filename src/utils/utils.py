"""Utility functions for serialization and common operations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib

from utils.logger import get_logger

logger = get_logger()
PROJECT_ROOT = Path(__file__).resolve().parents[2]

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


__all__ = ["save_object", "load_object"]

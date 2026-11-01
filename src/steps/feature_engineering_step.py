"""ZenML step for feature engineering, encoding, scaling, and artifact storage."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import pandas as pd
from zenml import step

from components.feature_engineering import FeatureEngineering
from utils.logger import get_logger

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "feature_engineering_config.yaml"
logger = get_logger()


@step
def feature_engineering_step(
    dataset_path: Path,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
) -> tuple[
    Annotated[Path, "x_train_path"],
    Annotated[Path, "x_test_path"],
    Annotated[Path, "y_train_path"],
    Annotated[Path, "y_test_path"],
    Annotated[Path, "preprocessor_path"],
]:
    """Transform raw features into model-ready arrays with preprocessing pipeline.

    This step orchestrates the complete feature engineering pipeline:
    1. Loads versioned dataset from previous ingestion step
    2. Splits data into train/test partitions
    3. Creates missing value indicators
    4. Builds preprocessing pipeline (imputation, encoding, scaling)
    5. Fits on training data and transforms both sets
    6. Saves processed arrays and fitted preprocessor

    Args:
        dataset_path: Path to the versioned dataset CSV from ingestion step.
        config_path: Path to the YAML configuration file for feature engineering.

    Returns:
        Tuple of paths to (X_train.npy, X_test.npy, y_train.npy, y_test.npy, preprocessor.dill).
    """

    logger.info(
        "Starting feature engineering step",
        dataset_path=str(dataset_path),
        config_path=str(config_path),
    )

    try:
        # Initialize the feature engineering component
        feature_eng = FeatureEngineering(config_path=config_path)

        # Load the dataset
        logger.info("Loading dataset", path=str(dataset_path))
        data = pd.read_csv(dataset_path)
        logger.info("Dataset loaded", row_count=len(data), column_count=len(data.columns))

        # Split data into train/test
        logger.info("Splitting data into train and test sets")
        x_train, x_test, y_train, y_test = feature_eng.split_data(data)
        logger.info(
            "Data split complete",
            train_rows=len(x_train),
            test_rows=len(x_test),
        )

        # Apply feature transformations
        logger.info("Applying feature engineering transformations")
        x_train_processed, x_test_processed, preprocessor = feature_eng.fit_transform(
            x_train, x_test
        )
        logger.info(
            "Transformations applied",
            train_features=x_train_processed.shape[1],
            test_features=x_test_processed.shape[1],
        )

        # Get feature names for logging
        feature_names = feature_eng.get_feature_names(preprocessor)
        logger.info(
            "Feature names extracted",
            feature_count=len(feature_names),
            first_five=feature_names[:5],
        )

        # Save artifacts to feature store
        logger.info("Saving feature engineering artifacts")
        artifact_paths = feature_eng.save_artifacts(
            preprocessor=preprocessor,
            x_train=x_train_processed,
            x_test=x_test_processed,
            y_train=y_train,
            y_test=y_test,
        )

        logger.info(
            "Feature engineering step completed",
            artifacts=list(artifact_paths.keys()),
        )

        return (
            artifact_paths["X_train"],
            artifact_paths["X_test"],
            artifact_paths["y_train"],
            artifact_paths["y_test"],
            artifact_paths["preprocessor"],
        )

    except FileNotFoundError as exc:
        logger.error("Feature engineering failed: file not found", error=str(exc))
        raise
    except ValueError as exc:
        logger.error("Feature engineering failed: validation error", error=str(exc))
        raise
    except KeyError as exc:
        logger.error("Feature engineering failed: missing column", error=str(exc))
        raise
    except Exception as exc:
        logger.error("Feature engineering failed: unexpected error", error=str(exc))
        raise


__all__ = ["feature_engineering_step"]

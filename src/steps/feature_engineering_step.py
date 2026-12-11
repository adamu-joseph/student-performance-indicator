"""ZenML step for feature engineering, encoding, scaling, and transformation."""

from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from zenml import step

from components import FeatureEngineering, FeatureEngineeringConfig
from utils.logger import get_logger

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "feature_engineering_config.yaml"
logger = get_logger()


@step
def feature_engineering_config_step(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
) -> Annotated[FeatureEngineeringConfig, "feature_config"]:
    """Load and validate the feature engineering configuration.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        A validated FeatureEngineeringConfig instance.

    Raises:
        FileNotFoundError: If configuration file is not found.
        ValueError: If configuration is invalid.
    """
    logger.info("Loading feature engineering config", config_path=str(config_path))

    try:
        config = FeatureEngineeringConfig.from_yaml(config_path, logger)
        logger.info("Feature engineering configuration loaded successfully")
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
def feature_engineering_step(
    data: pd.DataFrame,
    config: FeatureEngineeringConfig,
) -> tuple[
    Annotated[list[str], "feature_names"],
    Annotated[np.ndarray, "x_train"],
    Annotated[np.ndarray, "x_test"],
    Annotated[np.ndarray, "y_train"],
    Annotated[np.ndarray, "y_test"],
    Annotated[ColumnTransformer, "preprocessor"],
]:
    """Transform raw features into model-ready arrays with preprocessing pipeline.

    This step orchestrates the complete feature engineering pipeline:
    1. Splits data into train/test partitions
    2. Creates missing value indicators for columns where missingness is informative
    3. Builds preprocessing pipeline (imputation, encoding, scaling)
    4. Fits preprocessor on training data and transforms both sets
    5. Returns feature names, processed arrays, and fitted preprocessor as ZenML artifacts

    ZenML automatically serializes and stores all returned artifacts.

    Args:
        data: Cleaned and validated DataFrame from validation step.
        config: A validated FeatureEngineeringConfig instance.

    Returns:
        Tuple of (feature_names, X_train, X_test, y_train, y_test, preprocessor)
        as ZenML artifacts.
    """
    logger.info(
        "Starting feature engineering",
        row_count=len(data),
        column_count=len(data.columns),
    )

    try:
        # Initialize the feature engineering component with config
        feature_eng = FeatureEngineering(config, logger)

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
            train_shape=x_train_processed.shape,
            test_shape=x_test_processed.shape,
        )

        # Get feature names for logging (may fail with FunctionTransformer)
        feature_names = feature_eng.get_feature_names(preprocessor)
        if feature_names:
            logger.info(
                "Feature names extracted",
                feature_count=len(feature_names),
                first_five=feature_names[:5],
            )
        else:
            logger.warning(
                "Feature name extraction skipped (preprocessor contains FunctionTransformer)"
            )

        # Convert y_train and y_test to numpy arrays
        y_train_array = (
            y_train.to_numpy() if isinstance(y_train, pd.Series) else y_train
        )
        y_test_array = y_test.to_numpy() if isinstance(y_test, pd.Series) else y_test

        logger.info(
            "Feature engineering complete",
            x_train_shape=x_train_processed.shape,
            x_test_shape=x_test_processed.shape,
            y_train_shape=y_train_array.shape,
            y_test_shape=y_test_array.shape,
        )

        # ZenML automatically handles artifact storage
        return (
            feature_names,
            x_train_processed,
            x_test_processed,
            y_train_array,
            y_test_array,
            preprocessor
            
        )

    except ValueError as exc:
        logger.error("Feature engineering failed: validation error", error=str(exc))
        raise
    except KeyError as exc:
        logger.error("Feature engineering failed: missing column", error=str(exc))
        raise
    except Exception as exc:
        logger.error("Feature engineering failed: unexpected error", error=str(exc))
        raise


__all__ = ["feature_engineering_config_step", "feature_engineering_step"]

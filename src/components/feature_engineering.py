"""Feature engineering: imputation, encoding, scaling, and feature store registration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
)

from utils.logger import ProjectLogger, get_logger


@dataclass(frozen=True)
class FeatureEngineeringConfig:
    """Configuration for feature transformation and storage."""

    test_size: float
    random_state: int
    target_column: str
    use_tutoring_pipeline: bool
    ordinal_mappings: dict[str, list[str]]
    nominal_mappings: dict[str, list[str]]
    binary_mappings: dict[str, list[str]]
    scaling_columns: tuple[str, ...]
    scaling_method: str
    missing_indicator_columns: tuple[str, ...]

    required: ClassVar[frozenset[str]] = frozenset(
        {
            "target_column",
            "test_size",
            "random_state",
        }
    )
    logger: ClassVar[ProjectLogger] = get_logger()

    @classmethod
    def from_yaml(
        cls, config_path: Path | str, logger: ProjectLogger | None = None
    ) -> FeatureEngineeringConfig:
        """Load and validate feature engineering settings from YAML.

        Args:
            config_path: Path to the YAML configuration file.
            logger: Logger instance to use for logging.

        Returns:
            A validated FeatureEngineeringConfig instance.
        """
        cls.logger = logger or get_logger()

        cls.logger.info(
            "Loading feature engineering configuration", path=str(config_path)
        )

        path = Path(config_path)
        cls._validate_config_path(path)

        raw = cls._load_config(path)
        config_sections = cls._extract_config_sections(raw)
        cls._validate_config_sections(config_sections)

        # Extract encoding mappings
        ordinal_mappings, nominal_mappings, binary_mappings = (
            cls._extract_encoding_mappings(config_sections["encoding"])
        )

        cls.logger.info("Feature engineering configuration loaded successfully")

        return cls(
            test_size=float(config_sections["config"]["test_size"]),
            random_state=int(config_sections["config"]["random_state"]),
            target_column=str(config_sections["config"].get("target_column", "")),
            use_tutoring_pipeline=config_sections["config"].get(
                "use_tutoring_pipeline", False
            ),
            ordinal_mappings=ordinal_mappings,
            nominal_mappings=nominal_mappings,
            binary_mappings=binary_mappings,
            scaling_columns=tuple(config_sections["scaling"].get("columns", [])),
            scaling_method=str(
                config_sections["scaling"].get("method", "RobustScaler")
            ),
            missing_indicator_columns=tuple(
                config_sections["imputation"].get("missing_indicator_columns", [])
            ),
        )

    @classmethod
    def _validate_config_path(cls, path: Path) -> None:
        """Validate that the config file exists.

        Args:
            path: Path to the configuration file.

        Raises:
            FileNotFoundError: If config file doesn't exist.
        """
        if not path.exists():
            cls.logger.error("Feature engineering config not found", path=str(path))
            raise FileNotFoundError(f"Feature engineering config not found: {path}")

    @classmethod
    def _load_config(cls, path: Path) -> dict[str, Any]:
        """Load YAML configuration from file.

        Args:
            path: Path to the YAML configuration file.

        Returns:
            Dictionary containing the parsed YAML content.

        Raises:
            ValueError: If YAML parsing fails.
        """
        try:
            with path.open("r", encoding="utf-8") as config_file:
                raw = yaml.safe_load(config_file) or {}
                return raw
        except yaml.YAMLError as error:
            cls.logger.error("Failed to parse feature engineering YAML", path=str(path))
            raise ValueError(f"Invalid feature engineering YAML: {path}") from error

    @staticmethod
    def _extract_config_sections(raw: dict[str, Any]) -> dict[str, dict[str, Any]]:
        """Extract configuration sections from raw YAML.

        Args:
            raw: Raw YAML dictionary.

        Returns:
            Dictionary with config, encoding, scaling, and imputation sections.
        """
        return {
            "config": raw.get("config", {}),
            "encoding": raw.get("encoding", {}),
            "scaling": raw.get("scaling", {}),
            "imputation": raw.get("imputation", {}),
        }

    @classmethod
    def _validate_config_sections(cls, sections: dict[str, dict[str, Any]]) -> None:
        """Validate that required config sections and keys are present.

        Args:
            sections: Dictionary of config sections.

        Raises:
            ValueError: If config structure is invalid or required keys are missing.
        """
        config = sections["config"]

        if not isinstance(config, dict):
            cls.logger.error("Feature engineering config must be a mapping")
            raise ValueError("Feature engineering config must be a mapping")

        use_tutoring_pipeline = config.get("use_tutoring_pipeline", False)
        if not isinstance(use_tutoring_pipeline, bool):
            cls.logger.error(
                "use_tutoring_pipeline must be a boolean",
                value=use_tutoring_pipeline,
            )
            raise ValueError("use_tutoring_pipeline must be a boolean")

        missing = cls.required.difference(config.keys())
        if missing:
            cls.logger.error(
                "Missing feature engineering config keys", missing=sorted(missing)
            )
            raise ValueError(
                f"Missing feature engineering config keys: {sorted(missing)}"
            )

    @staticmethod
    def _extract_encoding_mappings(
        encoding: dict[str, Any],
    ) -> tuple[dict[str, list[str]], dict[str, list[str]], dict[str, list[str]]]:
        """Extract ordinal, nominal, and binary encoding mappings.

        Args:
            encoding: Encoding section from config.

        Returns:
            Tuple of (ordinal_mappings, nominal_mappings, binary_mappings).
        """
        # For ordinal features: keep explicit order
        ordinal_raw = encoding.get("ordinal", {})
        ordinal_mappings = {
            col: list(mapping.keys()) if isinstance(mapping, dict) else list(mapping)
            for col, mapping in ordinal_raw.items()
        }

        # For nominal features: keep categories as strings (no numeric mapping)
        nominal_raw = encoding.get("nominal", {})
        nominal_mappings = {
            col: list(mapping.keys()) if isinstance(mapping, dict) else list(mapping)
            for col, mapping in nominal_raw.items()
        }

        # For binary features: extract category list
        binary_raw = encoding.get("binary", {})
        binary_mappings = {
            col: list(mapping.keys()) if isinstance(mapping, dict) else list(mapping)
            for col, mapping in binary_raw.items()
        }

        return ordinal_mappings, nominal_mappings, binary_mappings


class FeatureEngineering:
    """Transform raw data into model-ready features with versioned artifacts."""

    def __init__(self, config: FeatureEngineeringConfig, logger) -> None:
        """Initialize feature engineering with the provided configuration.

        Args:
            config: A validated FeatureEngineeringConfig instance.
            logger: Logger instance to use for logging.
        """
        self.config = config
        self.logger = logger

    def split_data(
        self, data: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """Split the dataset into train and test partitions.

        Args:
            data: The full dataset including the target column.

        Returns:
            A tuple of (X_train, X_test, y_train, y_test).
        """

        target = self.config.target_column
        if target not in data.columns:
            self.logger.error("Target column not found in data", target=target)
            raise ValueError(f"Target column '{target}' not found in data")

        features = data.drop(columns=[target])
        labels = data[target]

        x_train, x_test, y_train, y_test = train_test_split(
            features,
            labels,
            test_size=self.config.test_size,
            random_state=self.config.random_state,
        )

        self.logger.info(
            "Data split complete",
            train_size=len(x_train),
            test_size=len(x_test),
        )

        return x_train, x_test, y_train, y_test

    def create_missing_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """Add binary flags for columns where missingness may be informative.

        Args:
            data: Feature DataFrame (without target).

        Returns:
            A copy of the DataFrame with additional ``*_missing`` columns.
        """
        self.logger.info("Creating missing value indicators")

        result = data.copy()
        indicators_created = 0
        for col in self.config.missing_indicator_columns:
            if col in result.columns and result[col].isna().any():
                result[f"{col}_missing"] = result[col].isna().astype(int)
                indicators_created += 1
                self.logger.debug(
                    "Missing indicator created",
                    column=col,
                    missing_count=result[col].isna().sum(),
                )

        self.logger.info(
            "Missing indicator creation complete", indicators_created=indicators_created
        )
        return result

    def _get_scaler(self) -> Any:
        """Get scaler instance from configuration.

        Returns:
            Instantiated scaler based on config scaling_method.

        Raises:
            ValueError: If scaling method is unknown.
        """
        scaler_map = {
            "functiontransformer": FunctionTransformer,
            "onehotencoder": OneHotEncoder,
            "ordinalencoder": OrdinalEncoder,
            "robustscaler": RobustScaler,
        }

        scaler_class = scaler_map.get(self.config.scaling_method.lower())

        if scaler_class is None:
            self.logger.error(
                "Unknown scaling method", method=self.config.scaling_method
            )
            raise ValueError(f"Unknown scaling method: {self.config.scaling_method}")

        return scaler_class()

    def _build_numeric_pipeline(
        self, x_train: pd.DataFrame, scaler: Any
    ) -> tuple[str, Pipeline, list[str]] | None:
        """Build pipeline for standard numeric features.

        Args:
            x_train: Training DataFrame to check column presence.
            scaler: Scaler instance to use.

        Returns:
            Transformer tuple (name, pipeline, columns) or None if no columns.
        """

        if (
            isinstance(self.config.use_tutoring_pipeline, bool)
            and self.config.use_tutoring_pipeline
        ):
            numeric_cols = [
                col
                for col in self.config.scaling_columns
                if col in x_train.columns and col != "Tutoring_Sessions"
            ]
        else:
            numeric_cols = [
                col for col in self.config.scaling_columns if col in x_train.columns
            ]

        if not numeric_cols:
            return None

        numeric_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", scaler),
            ]
        )
        self.logger.info(
            "Numeric features pipeline initialized", numeric_count=len(numeric_cols)
        )
        return ("numeric", numeric_pipeline, numeric_cols)

    def _build_tutoring_pipeline(
        self, x_train: pd.DataFrame, scaler: Any
    ) -> tuple[str, Pipeline, list[str]] | None:
        """Build pipeline for Tutoring_Sessions with log transformation.

        Args:
            x_train: Training DataFrame to check column presence.
            scaler: Scaler instance to use.

        Returns:
            Transformer tuple (name, pipeline, columns) or None if column missing.
        """
        if not self.config.use_tutoring_pipeline:
            return None

        if "Tutoring_Sessions" not in x_train.columns:
            self.logger.warning("Tutoring_Sessions column missing from training data")
            return None

        tutoring_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "log",
                    FunctionTransformer(
                        func=np.log1p,
                        inverse_func=np.expm1,
                        validate=True,
                        feature_names_out="one-to-one",
                    ),
                ),
                ("scaler", scaler),
            ]
        )
        self.logger.info("Tutoring_Sessions pipeline initialized")
        return ("tutoring", tutoring_pipeline, ["Tutoring_Sessions"])

    def _build_ordinal_pipeline(
        self, x_train: pd.DataFrame, scaler: Any
    ) -> tuple[str, Pipeline, list[str]] | None:
        """Build pipeline for ordinal categorical features.

        Args:
            x_train: Training DataFrame to check column presence.

        Returns:
            Transformer tuple (name, pipeline, columns) or None if no columns.
        """
        # Do nothing in scaler. Helps give pipeline build functions uniformity
        if scaler:
            pass

        ordinal_cols = [
            col for col in self.config.ordinal_mappings if col in x_train.columns
        ]

        if not ordinal_cols:
            return None

        ordinal_categories = [self.config.ordinal_mappings[col] for col in ordinal_cols]
        ordinal_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "encoder",
                    OrdinalEncoder(
                        categories=ordinal_categories,
                        handle_unknown="use_encoded_value",
                        unknown_value=-1,
                    ),
                ),
            ]
        )
        self.logger.info(
            "Ordinal features pipeline initialized", ordinal_count=len(ordinal_cols)
        )
        return ("ordinal", ordinal_pipeline, ordinal_cols)

    def _build_nominal_pipeline(
        self, x_train: pd.DataFrame, scaler: Any
    ) -> tuple[str, Pipeline, list[str]] | None:
        """Build pipeline for nominal categorical features.

        Args:
            x_train: Training DataFrame to check column presence.

        Returns:
            Transformer tuple (name, pipeline, columns) or None if no columns.
        """

        # Do nothing in scaler. Helps give pipeline build functions uniformity
        if scaler:
            pass

        nominal_cols = [
            col for col in self.config.nominal_mappings if col in x_train.columns
        ]

        if not nominal_cols:
            return None

        nominal_categories = [self.config.nominal_mappings[col] for col in nominal_cols]
        nominal_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "encoder",
                    OneHotEncoder(
                        drop="if_binary",
                        categories=nominal_categories,
                        handle_unknown="ignore",
                        sparse_output=False,
                    ),
                ),
            ]
        )
        self.logger.info(
            "Nominal features pipeline initialized", nominal_count=len(nominal_cols)
        )
        return ("nominal", nominal_pipeline, nominal_cols)

    def _build_binary_pipeline(
        self, x_train: pd.DataFrame, scaler: Any
    ) -> tuple[str, Pipeline, list[str]] | None:
        """Build pipeline for binary categorical features.

        Args:
            x_train: Training DataFrame to check column presence.

        Returns:
            Transformer tuple (name, pipeline, columns) or None if no columns.
        """

        # Do nothing in scaler. Helps give pipeline build functions uniformity
        if scaler:
            pass

        binary_cols = [
            col for col in self.config.binary_mappings if col in x_train.columns
        ]

        if not binary_cols:
            return None

        binary_categories = [self.config.binary_mappings[col] for col in binary_cols]
        binary_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "encoder",
                    OneHotEncoder(
                        drop="if_binary",
                        categories=binary_categories,
                        handle_unknown="ignore",
                        sparse_output=False,
                    ),
                ),
            ]
        )
        self.logger.info(
            "Binary features pipeline initialized", binary_count=len(binary_cols)
        )
        return ("binary", binary_pipeline, binary_cols)

    def build_preprocessor(self, x_train: pd.DataFrame) -> ColumnTransformer:
        """Build a sklearn preprocessing pipeline from configuration.

        Args:
            x_train: Training feature DataFrame used to determine column presence.

        Returns:
            A configured but unfitted ColumnTransformer.
        """

        pipeline_build_functions = (
            self._build_numeric_pipeline,
            self._build_tutoring_pipeline,
            self._build_ordinal_pipeline,
            self._build_nominal_pipeline,
            self._build_binary_pipeline,
        )

        transformers: list[tuple[str, Any, list[str]]] = []

        # Get scaler instance
        scaler = self._get_scaler()

        # Build each pipeline
        for func in pipeline_build_functions:
            _tf = func(x_train, scaler)
            if _tf:
                transformers.append(_tf)

        # Add missing indicator columns (passthrough)
        indicator_cols = [
            f"{col}_missing"
            for col in self.config.missing_indicator_columns
            if f"{col}_missing" in x_train.columns
        ]
        if indicator_cols:
            transformers.append(("indicators", "passthrough", indicator_cols))
            self.logger.info(
                "Missing indicator features included",
                indicator_count=len(indicator_cols),
            )

        preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")

        self.logger.info("Preprocessor built", transformer_count=len(transformers))
        return preprocessor

    def fit_transform(
        self,
        x_train: pd.DataFrame,
        x_test: pd.DataFrame,
    ) -> tuple[np.ndarray, np.ndarray, ColumnTransformer]:
        """Create missing indicators, build the preprocessor, fit, and transform.

        Args:
            x_train: Training feature DataFrame.
            x_test: Test feature DataFrame.

        Returns:
            A tuple of (X_train_processed, X_test_processed, fitted_preprocessor).
        """
        self.logger.info(
            "Starting feature transformation",
            train_shape=x_train.shape,
            test_shape=x_test.shape,
        )

        try:
            x_train = self.create_missing_indicators(x_train)
            x_test = self.create_missing_indicators(x_test)

            preprocessor = self.build_preprocessor(x_train)

            self.logger.info("Fitting preprocessor on training data")
            x_train_processed = preprocessor.fit_transform(x_train)

            self.logger.info("Transforming test data")
            x_test_processed = preprocessor.transform(x_test)

            self.logger.info(
                "Feature transformation complete",
                train_shape=x_train_processed.shape,
                test_shape=x_test_processed.shape,
            )
            return x_train_processed, x_test_processed, preprocessor

        except Exception as exc:
            self.logger.error("Feature transformation failed", error=str(exc))
            raise

    def get_feature_names(self, preprocessor: ColumnTransformer) -> list[str]:
        """Extract ordered feature names from a fitted preprocessor.

        Args:
            preprocessor: A fitted ColumnTransformer.

        Returns:
            List of feature names in output column order, or empty list if extraction fails.
        """
        try:
            return list(preprocessor.get_feature_names_out())
        except (AttributeError, NotImplementedError, RuntimeError, ValueError) as exc:
            self.logger.warning(
                "Could not extract feature names from preprocessor (FunctionTransformer doesn't support this)",
                error=str(exc),
            )
            # Return empty list as fallback - feature names are for logging only
            return []


__all__ = ["FeatureEngineeringConfig", "FeatureEngineering"]

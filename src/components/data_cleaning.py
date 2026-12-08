"""Data cleaning operations for handling missing values, duplicates, and outliers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import yaml

from utils.logger import ProjectLogger, get_logger


@dataclass(frozen=True)
class DataCleaningConfig:
    """Configuration for data cleaning strategies and rules."""

    output_dir: str
    target_col: str
    numeric_strategy: str
    categorical_strategy: str
    target_strategy: str
    column_specific_strategies: dict[str, str]
    duplicate_strategy: str
    duplicate_subset: tuple[str, ...] | None
    outlier_method: str
    iqr_multiplier: float
    outlier_exclude_columns: tuple[str, ...]
    apply_to_numeric_only: bool
    type_corrections: dict[str, str]
    check_no_missing_in_target: bool
    check_duplicates_removed: bool
    minimum_rows_retained: int

    required: ClassVar[frozenset[str]] = frozenset()
    logger: ClassVar[ProjectLogger] = get_logger()

    @classmethod
    def from_yaml(
        cls, config_path: Path | str, logger: ProjectLogger | None = None
    ) -> DataCleaningConfig:
        """Load and validate data cleaning settings from YAML.

        Args:
            config_path: Path to the YAML configuration file.
            logger: Logger instance to use for logging.

        Returns:
            A validated DataCleaningConfig instance.
        """
        if logger is not None:
            cls.logger = logger

        cls.logger.info("Loading data cleaning configuration", path=str(config_path))

        path = Path(config_path)
        cls._validate_path(path)
        raw_config = cls._load_config(path)
        values = cls._get_required_values(raw_config)
        cls._validate_config_values(values)

        cls.logger.info("Data cleaning configuration loaded successfully")

        return cls(
            output_dir=str(values["config"].get("output_dir")),
            target_col=str(values["config"].get("target_col", "")),
            numeric_strategy=str(
                values["missing_value_strategies"].get("numeric_strategy", "median")
            ),
            categorical_strategy=str(
                values["missing_value_strategies"].get("categorical_strategy", "mode")
            ),
            target_strategy=str(
                values["missing_value_strategies"].get("target_strategy", "none")
            ),
            column_specific_strategies=dict(
                values.get("column_specific_strategies", {})
            ),
            duplicate_strategy=str(
                values["duplicate_handling"].get("strategy", "remove")
            ),
            duplicate_subset=(
                tuple(values["duplicate_handling"].get("subset", []))
                if values["duplicate_handling"].get("subset")
                else None
            ),
            outlier_method=str(values["outlier_handling"].get("method", "cap")),
            iqr_multiplier=float(values["outlier_handling"].get("iqr_multiplier", 1.5)),
            outlier_exclude_columns=tuple(
                values["outlier_handling"].get("exclude_columns", [])
            ),
            apply_to_numeric_only=bool(
                values["outlier_handling"].get("apply_to_numeric_only", True)
            ),
            type_corrections=dict(values.get("type_corrections", {})),
            check_no_missing_in_target=bool(
                values["post_cleaning_validation"].get(
                    "check_no_missing_in_target", True
                )
            ),
            check_duplicates_removed=bool(
                values["post_cleaning_validation"].get("check_duplicates_removed", True)
            ),
            minimum_rows_retained=int(
                values["post_cleaning_validation"].get("minimum_rows_retained", 4500)
            ),
        )

    @classmethod
    def _validate_path(cls, path: Path) -> None:
        """Validate that the configuration file exists."""
        if not path.exists():
            cls.logger.error("Cleaning config not found", path=str(path))
            raise FileNotFoundError(f"Cleaning config not found: {path}")

    @classmethod
    def _load_config(cls, path: Path) -> dict[str, Any]:
        """Load the YAML configuration file."""
        try:
            with path.open("r", encoding="utf-8") as config_file:
                raw_config: dict[str, Any] = yaml.safe_load(config_file) or {}
            return raw_config
        except yaml.YAMLError as error:
            cls.logger.error("Failed to parse cleaning YAML", path=str(path))
            raise ValueError(f"Invalid cleaning YAML: {path}") from error

    @classmethod
    def _get_required_values(cls, raw_config: dict[str, Any]) -> dict[str, Any]:
        """Extract required sections from the configuration."""
        try:
            config = raw_config.get("config", {})
            missing_value_strategies = raw_config.get("missing_value_strategies", {})
            column_specific_strategies = raw_config.get(
                "column_specific_strategies", {}
            )
            duplicate_handling = raw_config.get("duplicate_handling", {})
            outlier_handling = raw_config.get("outlier_handling", {})
            type_corrections = raw_config.get("type_corrections", {})
            post_cleaning_validation = raw_config.get("post_cleaning_validation", {})

            return {
                "config": config,
                "missing_value_strategies": missing_value_strategies,
                "column_specific_strategies": column_specific_strategies,
                "duplicate_handling": duplicate_handling,
                "outlier_handling": outlier_handling,
                "type_corrections": type_corrections,
                "post_cleaning_validation": post_cleaning_validation,
            }
        except KeyError as exc:
            cls.logger.error("Could not find required sections in config file")
            raise KeyError("Could not find required sections in config file") from exc

    @staticmethod
    def _validate_config_values(values: dict[str, Any]) -> None:
        """Validate configuration values."""
        if not isinstance(values.get("config"), dict):
            raise ValueError("'config' section must be a mapping")

        if not isinstance(values.get("missing_value_strategies"), dict):
            raise ValueError("'missing_value_strategies' section must be a mapping")

        if not isinstance(values.get("duplicate_handling"), dict):
            raise ValueError("'duplicate_handling' section must be a mapping")

        if not isinstance(values.get("outlier_handling"), dict):
            raise ValueError("'outlier_handling' section must be a mapping")


class DataCleaning:
    """Clean dataset by handling missing values, duplicates, and outliers."""

    def __init__(
        self, config: DataCleaningConfig, logger: ProjectLogger | None = None
    ) -> None:
        """Initialize data cleaning with the provided configuration.

        Args:
            config: A validated DataCleaningConfig instance.
            logger: Logger instance to use for logging.
        """
        self.config = config
        self.logger = logger or get_logger()

    def clean(self, data: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Run all cleaning operations and return cleaned data with report.

        Args:
            data: The dataset to clean.

        Returns:
            A tuple of (cleaned DataFrame, cleaning report dict).
        """
        self.logger.info("Started data cleaning", original_shape=data.shape)

        # Create a copy to avoid modifying original
        cleaned_data = data.copy()
        original_shape = data.shape

        # Track all cleaning operations
        cleaning_stats: dict[str, Any] = {}

        # 1. Handle missing values
        cleaned_data, missing_stats = self._handle_missing_values(cleaned_data)
        cleaning_stats["missing_values_handled"] = missing_stats

        # 2. Remove duplicates
        cleaned_data, duplicate_stats = self._remove_duplicates(cleaned_data)
        cleaning_stats["duplicates_removed"] = duplicate_stats

        # 3. Handle outliers
        cleaned_data, outlier_stats = self._handle_outliers(cleaned_data)
        cleaning_stats["outliers_handled"] = outlier_stats

        # 4. Correct data types
        cleaned_data, type_stats = self._correct_types(cleaned_data)
        cleaning_stats["types_corrected"] = type_stats

        # Generate comprehensive report
        report = self._generate_report(
            original_shape, cleaned_data.shape, cleaning_stats
        )

        self.logger.info(
            "Completed data cleaning",
            original_shape=original_shape,
            cleaned_shape=cleaned_data.shape,
            rows_removed=report["rows_removed"],
        )

        return cleaned_data, report

    def _handle_missing_values(
        self, data: pd.DataFrame
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Apply missing value imputation strategies.

        Args:
            data: DataFrame with potential missing values.

        Returns:
            Tuple of (DataFrame with imputed values, imputation statistics).
        """
        self.logger.info("Handling missing values")
        stats: dict[str, dict[str, Any]] = {}
        data_cleaned = data.copy()

        # Get columns with missing values
        missing_cols = data_cleaned.columns[data_cleaned.isnull().any()].tolist()

        if not missing_cols:
            self.logger.info("No missing values found")
            return data_cleaned, stats

        for col in missing_cols:
            missing_count = data_cleaned[col].isnull().sum()

            # Determine strategy for this column
            if col in self.config.column_specific_strategies:
                strategy = self.config.column_specific_strategies[col]
            elif (
                col == self.config.target_col
                and self.config.check_no_missing_in_target == True
            ):
                strategy = self.config.target_strategy
            elif pd.api.types.is_numeric_dtype(data_cleaned[col]):
                strategy = self.config.numeric_strategy
            else:
                strategy = self.config.categorical_strategy

            # Apply strategy
            if strategy == "median" and pd.api.types.is_numeric_dtype(
                data_cleaned[col]
            ):
                if col == self.config.target_col:
                    continue
                fill_value = data_cleaned[col].median()
                data_cleaned[col] = data_cleaned[col].fillna(fill_value)
            elif strategy == "mean" and pd.api.types.is_numeric_dtype(
                data_cleaned[col]
            ):
                if col == self.config.target_col:
                    continue
                fill_value = data_cleaned[col].mean()
                data_cleaned[col] = data_cleaned[col].fillna(fill_value)
            elif strategy == "mode":
                if col == self.config.target_col:
                    continue
                fill_value = (
                    data_cleaned[col].mode()[0]
                    if not data_cleaned[col].mode().empty
                    else None
                )
                if fill_value is not None:
                    data_cleaned[col] = data_cleaned[col].fillna(fill_value)
            elif strategy == "drop":
                data_cleaned.dropna(subset=[col], inplace=True)
            elif strategy == "none":
                pass  # No imputation
            else:
                self.logger.warning(f"Unknown strategy '{strategy}' for column '{col}'")

            stats[col] = {
                "strategy": strategy,
                "missing_count": int(missing_count),
                "imputed": int(missing_count) if strategy != "none" else 0,
            }

            self.logger.debug(
                "Column missing values handled",
                column=col,
                strategy=strategy,
                missing_count=missing_count,
            )

        self.logger.info(
            "Missing value handling complete",
            columns_processed=len(stats),
            total_imputed=sum(s["imputed"] for s in stats.values()),
        )
        return data_cleaned, stats

    def _remove_duplicates(
        self, data: pd.DataFrame
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Remove duplicate rows based on configuration.

        Args:
            data: DataFrame potentially containing duplicates.

        Returns:
            Tuple of (DataFrame with duplicates removed, duplicate statistics).
        """
        self.logger.info("Removing duplicates")
        original_rows = len(data)

        if self.config.duplicate_strategy == "none":
            self.logger.info("Duplicate removal disabled")
            return data, {"count": 0, "strategy": "none"}

        data_cleaned = data.copy()
        subset_cols = (
            list(self.config.duplicate_subset) if self.config.duplicate_subset else None
        )

        if (
            self.config.duplicate_strategy == "remove"
            or self.config.duplicate_strategy == "keep_first"
        ):
            data_cleaned = data_cleaned.drop_duplicates(
                subset=subset_cols, keep="first"
            )
        elif self.config.duplicate_strategy == "keep_last":
            data_cleaned = data_cleaned.drop_duplicates(subset=subset_cols, keep="last")
        else:
            self.logger.warning(
                f"Unknown duplicate strategy: {self.config.duplicate_strategy}"
            )
            return data, {"count": 0, "strategy": self.config.duplicate_strategy}

        duplicates_removed = original_rows - len(data_cleaned)
        self.logger.info(f"Removed {duplicates_removed} duplicate rows")

        return data_cleaned, {
            "count": int(duplicates_removed),
            "strategy": self.config.duplicate_strategy,
            "subset": subset_cols,
        }

    def _handle_outliers(
        self, data: pd.DataFrame
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Handle outliers using IQR method.

        Args:
            data: DataFrame potentially containing outliers.

        Returns:
            Tuple of (DataFrame with outliers handled, outlier statistics).
        """
        self.logger.info("Handling outliers")

        if self.config.outlier_method == "none":
            self.logger.info("Outlier handling disabled")
            return data, {"method": "none", "columns_processed": {}}

        data_cleaned = data.copy()
        stats: dict[str, dict[str, Any]] = {}

        # Get numeric columns
        numeric_cols = data_cleaned.select_dtypes(include=[np.number]).columns.tolist()

        # Exclude specified columns
        numeric_cols = [
            col
            for col in numeric_cols
            if col not in self.config.outlier_exclude_columns
        ]

        for col in numeric_cols:
            Q1 = data_cleaned[col].quantile(0.25)
            Q3 = data_cleaned[col].quantile(0.75)
            IQR = Q3 - Q1

            lower_bound = Q1 - (self.config.iqr_multiplier * IQR)
            upper_bound = Q3 + (self.config.iqr_multiplier * IQR)

            # Count outliers
            outliers_mask = (data_cleaned[col] < lower_bound) | (
                data_cleaned[col] > upper_bound
            )
            outlier_count = outliers_mask.sum()

            if outlier_count > 0:
                if self.config.outlier_method == "cap":
                    # Cap outliers to boundaries
                    data_cleaned[col] = data_cleaned[col].clip(
                        lower=lower_bound, upper=upper_bound
                    )
                elif self.config.outlier_method == "remove":
                    # Remove rows with outliers
                    data_cleaned = data_cleaned[~outliers_mask]
                else:
                    self.logger.warning(
                        f"Unknown outlier method: {self.config.outlier_method}"
                    )
                    continue

                stats[col] = {
                    "method": self.config.outlier_method,
                    "count": int(outlier_count),
                    "lower_bound": float(lower_bound),
                    "upper_bound": float(upper_bound),
                }

        self.logger.info(f"Handled outliers in {len(stats)} columns")
        return data_cleaned, {
            "method": self.config.outlier_method,
            "columns_processed": stats,
        }

    def _correct_types(self, data: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Apply data type corrections.

        Args:
            data: DataFrame with columns to convert.

        Returns:
            Tuple of (DataFrame with corrected types, correction statistics).
        """
        self.logger.info("Correcting data types")

        if not self.config.type_corrections:
            self.logger.info("No type corrections configured")
            return data, {}

        data_cleaned = data.copy()
        stats: dict[str, dict[str, Any]] = {}

        for col, target_type in self.config.type_corrections.items():
            if col not in data_cleaned.columns:
                self.logger.warning(f"Column '{col}' not found for type correction")
                continue

            original_type = str(data_cleaned[col].dtype)

            try:
                if target_type == "int":
                    data_cleaned[col] = data_cleaned[col].astype(int)
                elif target_type == "float":
                    data_cleaned[col] = data_cleaned[col].astype(float)
                elif target_type == "str" or target_type == "string":
                    data_cleaned[col] = data_cleaned[col].astype(str)
                elif target_type == "category":
                    data_cleaned[col] = data_cleaned[col].astype("category")
                elif target_type == "datetime":
                    data_cleaned[col] = pd.to_datetime(data_cleaned[col])
                else:
                    self.logger.warning(
                        f"Unknown target type '{target_type}' for column '{col}'"
                    )
                    continue

                stats[col] = {"from": original_type, "to": target_type, "success": True}
                self.logger.info(
                    f"Converted column '{col}' from {original_type} to {target_type}"
                )

            except Exception as e:
                self.logger.error(
                    f"Failed to convert column '{col}' to {target_type}: {str(e)}"
                )
                stats[col] = {
                    "from": original_type,
                    "to": target_type,
                    "success": False,
                    "error": str(e),
                }

        return data_cleaned, stats

    def _generate_report(
        self,
        original_shape: tuple[int, int],
        cleaned_shape: tuple[int, int],
        cleaning_stats: dict[str, Any],
    ) -> dict[str, Any]:
        """Generate comprehensive cleaning report.

        Args:
            original_shape: Shape of original DataFrame.
            cleaned_shape: Shape of cleaned DataFrame.
            cleaning_stats: Statistics from all cleaning operations.

        Returns:
            Comprehensive cleaning report dictionary.
        """
        rows_removed = original_shape[0] - cleaned_shape[0]

        # Calculate total missing values handled
        total_missing_handled = sum(
            stats["imputed"]
            for stats in cleaning_stats.get("missing_values_handled", {}).values()
        )

        # Get duplicates removed
        duplicates_removed = cleaning_stats.get("duplicates_removed", {}).get(
            "count", 0
        )

        # Calculate total outliers handled
        outlier_info = cleaning_stats.get("outliers_handled", {})
        total_outliers = sum(
            stats["count"]
            for stats in outlier_info.get("columns_processed", {}).values()
        )

        # Build summary
        summary_parts = []
        if total_missing_handled > 0:
            summary_parts.append(f"{total_missing_handled} missing values imputed")
        if duplicates_removed > 0:
            summary_parts.append(f"{duplicates_removed} duplicate rows removed")
        if total_outliers > 0:
            summary_parts.append(f"{total_outliers} outliers handled")

        cleaning_summary = (
            "; ".join(summary_parts) if summary_parts else "No cleaning required"
        )

        report = {
            "output_dir": self.config.output_dir,
            "original_shape": original_shape,
            "cleaned_shape": cleaned_shape,
            "rows_removed": rows_removed,
            "missing_values_handled": cleaning_stats.get("missing_values_handled", {}),
            "duplicates_removed": duplicates_removed,
            "outliers_handled": outlier_info,
            "types_corrected": cleaning_stats.get("types_corrected", {}),
            "cleaning_summary": cleaning_summary,
            "post_validation": {
                "rows_retained": cleaned_shape[0],
                "meets_minimum_threshold": cleaned_shape[0]
                >= self.config.minimum_rows_retained,
            },
        }

        return report


__all__ = ["DataCleaningConfig", "DataCleaning"]

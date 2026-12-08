"""Data validation checks for schema consistency, missing values, and data quality."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import pandas as pd
import yaml

from utils.logger import ProjectLogger, get_logger


@dataclass(frozen=True)
class DataValidationConfig:
    """Configuration for dataset validation rules and thresholds."""

    output_dir: str
    target_column: str
    numeric_columns: tuple[str, ...]
    categorical_columns: tuple[str, ...]
    expected_categories: dict[str, tuple[str, ...]]
    max_missing_pct: float
    min_row_count: int
    numeric_ranges: dict[str, tuple[float, float]]

    required: ClassVar[frozenset[str]] = frozenset()
    logger: ClassVar[ProjectLogger] = get_logger()

    path_check_count = 0

    @classmethod
    def from_yaml(
        cls, config_path: Path | str, logger: ProjectLogger | None = None
    ) -> DataValidationConfig:
        """Load and validate data validation settings from YAML.

        Args:
            config_path: Path to the YAML configuration file.
            logger: Logger instance to use for logging.

        Returns:
            A validated DataValidationConfig instance.
        """
        cls.logger = logger or get_logger()

        cls.logger.info("Loading data validation configuration", path=str(config_path))

        path = Path(config_path)
        cls._validate_path(path)
        raw_config = cls._load_config(path)
        values = cls._get_required_values(raw_config)
        cls._validate_config_values(values)

        cls.logger.info("Data validation configuration loaded successfully")

        return cls(
            output_dir=str(values["config"].get("output_dir", "")),
            target_column=str(values["schema"].get("target_column")),
            numeric_columns=tuple(values["schema"].get("numeric_columns", [])),
            categorical_columns=tuple(values["schema"].get("categorical_columns", [])),
            expected_categories=cls._parse_expected_categories(values["schema"]),
            max_missing_pct=float(values["thresholds"].get("max_missing_pct")),
            min_row_count=int(values["thresholds"].get("min_row_count")),
            numeric_ranges=cls._parse_numeric_ranges(values["thresholds"]),
        )

    @classmethod
    def _validate_path(cls, path: Path) -> None:
        """Validate that the configuration file exists."""

        if not path.exists():
            cls.logger.error("Validation config not found", path=str(path))
            raise FileNotFoundError(f"Validation config not found: {path}")

    @classmethod
    def _load_config(cls, path: Path) -> dict[str, Any]:
        """Load the YAML configuration file."""
        try:
            with path.open("r", encoding="utf-8") as config_file:
                raw_config: dict[str, Any] = yaml.safe_load(config_file) or {}
            return raw_config
        except yaml.YAMLError as error:
            cls.logger.error("Failed to parse validation YAML", path=str(path))
            raise ValueError(f"Invalid validation YAML: {path}") from error

    @classmethod
    def _get_required_values(cls, raw_config: dict[str, Any]) -> dict[str, Any]:
        """Extract required sections from the configuration."""
        try:
            config = raw_config.get("config", {})
            schema = raw_config.get("schema", {})
            thresholds = raw_config.get("thresholds", {})

            return {
                "config": config,
                "schema": schema,
                "thresholds": thresholds,
            }
        except KeyError as exc:
            cls.logger.error("Could not find required sections in config file")
            raise KeyError("Could not find required sections in config file") from exc

    @staticmethod
    def _validate_config_values(values: dict[str, Any]) -> None:
        """Validate configuration values."""
        if not isinstance(values.get("config"), dict):
            raise ValueError("'config' section must be a mapping")

        if not isinstance(values.get("schema"), dict):
            raise ValueError("'schema' section must be a mapping")

        if not isinstance(values.get("thresholds"), dict):
            raise ValueError("'thresholds' section must be a mapping")

    @staticmethod
    def _parse_expected_categories(
        schema: dict[str, Any],
    ) -> dict[str, tuple[str, ...]]:
        """Parse expected categories from schema section."""
        expected_cats = {
            key: tuple(values)
            for key, values in schema.get("expected_categories", {}).items()
        }
        return expected_cats

    @staticmethod
    def _parse_numeric_ranges(
        thresholds: dict[str, Any],
    ) -> dict[str, tuple[float, float]]:
        """Parse numeric ranges from thresholds section."""
        ranges = {
            key: (float(bounds[0]), float(bounds[1]))
            for key, bounds in thresholds.get("numeric_ranges", {}).items()
        }
        return ranges


class DataValidation:
    """Validate dataset schema, missing values, ranges, and data quality."""

    def __init__(
        self, config: DataValidationConfig, logger: ProjectLogger | None = None
    ) -> None:
        """Initialize validation with the provided configuration.

        Args:
            config: A validated DataValidationConfig instance.
            logger: Logger instance to use for logging.
        """
        self.config = config
        self.logger = logger or get_logger()

    def validate(self, data: pd.DataFrame) -> tuple[str, dict[str, Any]]:
        """Run all validation checks and return a consolidated report.

        Args:
            data: The dataset to validate.

        Returns:
            A dictionary containing results for each validation check and
            an overall ``passed`` flag.
        """
        self.logger.info("Started data validation")

        report: dict[str, Any] = {
            "row_count": self._validate_row_count(data),
            "schema": self._validate_schema(data),
            "missing_values": self._validate_missing(data),
            "numeric_ranges": self._validate_ranges(data),
            "categorical_values": self._validate_categories(data),
            "target": self._validate_target(data),
        }

        report["passed"] = all(
            check.get("passed", False)
            for check in report.values()
            if isinstance(check, dict) and "passed" in check
        )

        status = "passed" if report["passed"] else "failed"
        self.logger.info("Data validation complete", status=status)

        return self.config.output_dir, report

    def _validate_row_count(self, data: pd.DataFrame) -> dict[str, Any]:
        """Check that the dataset meets the minimum row count."""
        self.logger.debug("Validating row count")

        count = len(data)
        passed = count >= self.config.min_row_count
        result = {
            "passed": passed,
            "row_count": count,
            "minimum_required": self.config.min_row_count,
        }
        if not passed:
            self.logger.warning(
                "Insufficient rows",
                row_count=count,
                minimum=self.config.min_row_count,
            )
        else:
            self.logger.debug("Row count validation passed", row_count=count)
        return result

    def _validate_schema(self, data: pd.DataFrame) -> dict[str, Any]:
        """Check that expected columns exist and data types are correct."""
        self.logger.debug("Validating schema")

        expected = (
            set(self.config.numeric_columns)
            | set(self.config.categorical_columns)
            | {self.config.target_column}
        )
        actual = set(data.columns)

        missing_cols = sorted(expected - actual)
        extra_cols = sorted(actual - expected)

        type_issues = []
        for col in self.config.numeric_columns:
            if col in actual and not pd.api.types.is_numeric_dtype(data[col]):
                type_issues.append(f"{col}: expected numeric, got {data[col].dtype}")

        passed = len(missing_cols) == 0 and len(type_issues) == 0
        result = {
            "passed": passed,
            "missing_columns": missing_cols,
            "extra_columns": extra_cols,
            "type_issues": type_issues,
        }
        if not passed:
            self.logger.warning("Schema validation failed", issues=result)
        else:
            self.logger.debug("Schema validation passed")
        return result

    def _validate_missing(self, data: pd.DataFrame) -> dict[str, Any]:
        """Check missing-value percentages against the configured threshold."""
        self.logger.debug("Validating missing values")

        missing_pct = data.isna().mean() * 100
        columns_with_missing = {
            col: round(float(pct), 2) for col, pct in missing_pct.items() if pct > 0
        }

        threshold_violations = {
            col: pct
            for col, pct in columns_with_missing.items()
            if pct > self.config.max_missing_pct
        }

        passed = len(threshold_violations) == 0
        result = {
            "passed": passed,
            "columns_with_missing": columns_with_missing,
            "threshold_violations": threshold_violations,
            "max_allowed_pct": self.config.max_missing_pct,
        }

        self.logger.info(
            "Max missing value percentage allowed",
            max_allowed=self.config.max_missing_pct,
        )
        if not passed:
            self.logger.warning(
                "Missing value threshold exceeded", violations=threshold_violations
            )
        else:
            self.logger.debug(
                "Missing value validation passed",
                columns_with_missing_count=len(columns_with_missing),
            )
        return result

    def _validate_ranges(self, data: pd.DataFrame) -> dict[str, Any]:
        """Check that numeric columns fall within expected ranges."""
        self.logger.debug("Validating numeric ranges")

        violations = {}
        for col, (low, high) in self.config.numeric_ranges.items():
            if col not in data.columns:
                self.logger.warning(
                    "Range validation skipped for missing column", column=col
                )
                continue
            col_min = float(data[col].min())
            col_max = float(data[col].max())
            if col_min < low or col_max > high:
                violations[col] = {
                    "expected": [low, high],
                    "actual": [col_min, col_max],
                }

        passed = len(violations) == 0
        result = {"passed": passed, "violations": violations}
        if not passed:
            self.logger.warning("Numeric range violations found", violations=violations)
        else:
            self.logger.debug("Numeric range validation passed")
        return result

    def _validate_categories(self, data: pd.DataFrame) -> dict[str, Any]:
        """Check that categorical columns contain only expected values."""
        self.logger.debug("Validating categorical values")

        violations = {}
        for col, expected_values in self.config.expected_categories.items():
            if col not in data.columns:
                self.logger.warning(
                    "Category validation skipped for missing column", column=col
                )
                continue
            actual = set(data[col].dropna().unique())
            unexpected = sorted(actual - set(expected_values))
            if unexpected:
                violations[col] = {
                    "unexpected_values": unexpected,
                    "expected_values": list(expected_values),
                }

        passed = len(violations) == 0
        result = {"passed": passed, "violations": violations}
        if not passed:
            self.logger.warning("Unexpected categorical values", violations=violations)
        else:
            self.logger.debug("Categorical validation passed")
        return result

    def _validate_target(self, data: pd.DataFrame) -> dict[str, Any]:
        """Validate that the target column exists, is numeric, and complete."""
        self.logger.debug("Validating target column")

        target = self.config.target_column
        if target not in data.columns:
            self.logger.error("Target column missing from dataset", target=target)
            return {"passed": False, "error": f"Target column '{target}' not found"}

        missing_count = int(data[target].isna().sum())
        is_numeric = bool(pd.api.types.is_numeric_dtype(data[target]))
        passed = missing_count == 0 and is_numeric

        result: dict[str, Any] = {
            "passed": passed,
            "missing_count": missing_count,
            "is_numeric": is_numeric,
        }
        if is_numeric:
            result["min"] = float(data[target].min())
            result["max"] = float(data[target].max())

        if not passed:
            self.logger.warning("Target validation failed", **result)
        else:
            self.logger.debug("Target validation passed", target=target)
        return result


__all__ = ["DataValidationConfig", "DataValidation"]

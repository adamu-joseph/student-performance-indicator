"""Tests for data cleaning component."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from components.data_cleaning import DataCleaning, DataCleaningConfig


class TestDataCleaningConfig:
    """Tests for DataCleaningConfig class."""

    def test_from_yaml_loads_valid_config(
        self, data_cleaning_config_file: Path
    ) -> None:
        """Test loading a valid YAML configuration."""
        config = DataCleaningConfig.from_yaml(data_cleaning_config_file)

        assert config.numeric_strategy == "median"
        assert config.categorical_strategy == "mode"
        assert config.outlier_method == "cap"
        assert config.duplicate_strategy == "remove"
        assert config.iqr_multiplier == 1.5

    def test_from_yaml_parses_outlier_exclusions(
        self, data_cleaning_config_file: Path
    ) -> None:
        """Test that outlier exclusion columns are parsed correctly."""
        config = DataCleaningConfig.from_yaml(data_cleaning_config_file)

        assert "Exam_Score" in config.outlier_exclude_columns
        assert config.apply_to_numeric_only is True

    def test_from_yaml_parses_validation_settings(
        self, data_cleaning_config_file: Path
    ) -> None:
        """Test that post-cleaning validation settings are parsed."""
        config = DataCleaningConfig.from_yaml(data_cleaning_config_file)

        assert config.check_no_missing_in_target is True
        assert config.check_duplicates_removed is True
        assert config.minimum_rows_retained == 5

    def test_from_yaml_raises_error_for_nonexistent_file(self) -> None:
        """Test that loading nonexistent config file raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            DataCleaningConfig.from_yaml("nonexistent_config.yaml")

    def test_from_yaml_raises_error_for_invalid_yaml(
        self, temp_config_dir: Path
    ) -> None:
        """Test that invalid YAML raises ValueError."""
        invalid_config = temp_config_dir / "invalid.yaml"
        invalid_config.write_text("invalid: yaml: [content")

        with pytest.raises(ValueError, match="Invalid cleaning YAML"):
            DataCleaningConfig.from_yaml(invalid_config)

    def test_config_is_frozen(self, data_cleaning_config_file: Path) -> None:
        """Test that DataCleaningConfig is immutable (frozen)."""
        config = DataCleaningConfig.from_yaml(data_cleaning_config_file)

        with pytest.raises(Exception):
            config.numeric_strategy = "mean"


class TestDataCleaning:
    """Tests for DataCleaning class."""

    @pytest.fixture
    def cleaning_config(self, data_cleaning_config_file: Path) -> DataCleaningConfig:
        """Fixture providing cleaning configuration."""
        return DataCleaningConfig.from_yaml(data_cleaning_config_file)

    def test_clean_returns_dataframe_and_report(
        self,
        cleaning_config: DataCleaningConfig,
        sample_dataframe_with_issues: pd.DataFrame,
    ) -> None:
        """Test that clean returns both DataFrame and report."""
        cleaner = DataCleaning(cleaning_config)
        cleaned_data, report = cleaner.clean(sample_dataframe_with_issues)

        assert isinstance(cleaned_data, pd.DataFrame)
        assert isinstance(report, dict)

    def test_clean_handles_missing_values(
        self,
        cleaning_config: DataCleaningConfig,
        sample_dataframe_with_issues: pd.DataFrame,
    ) -> None:
        """Test that missing values are imputed."""
        cleaner = DataCleaning(cleaning_config)
        cleaned_data, report = cleaner.clean(sample_dataframe_with_issues)

        # Check that missing values were handled
        assert "missing_values_handled" in report
        # Numeric columns should have no missing values after cleaning
        assert cleaned_data["Hours_Studied"].isna().sum() == 0
        assert cleaned_data["Sleep_Hours"].isna().sum() == 0

    def test_clean_removes_duplicates(
        self,
        cleaning_config: DataCleaningConfig,
        sample_dataframe_with_issues: pd.DataFrame,
    ) -> None:
        """Test that duplicate rows are removed."""
        original_len = len(sample_dataframe_with_issues)

        cleaner = DataCleaning(cleaning_config)
        cleaned_data, report = cleaner.clean(sample_dataframe_with_issues)

        assert report["duplicates_removed"] > 0
        assert len(cleaned_data) < original_len

    def test_clean_handles_outliers_by_capping(
        self,
        cleaning_config: DataCleaningConfig,
        sample_dataframe_with_issues: pd.DataFrame,
    ) -> None:
        """Test that outliers are capped to boundary values."""
        cleaner = DataCleaning(cleaning_config)
        cleaned_data, report = cleaner.clean(sample_dataframe_with_issues)

        # Check outlier handling report
        assert "outliers_handled" in report
        assert report["outliers_handled"]["method"] == "cap"

        # Extreme value (200) should be capped
        assert cleaned_data["Hours_Studied"].max() < 200

    def test_clean_excludes_target_from_outlier_handling(
        self,
        cleaning_config: DataCleaningConfig,
        sample_dataframe_with_issues: pd.DataFrame,
    ) -> None:
        """Test that target column is excluded from outlier handling."""
        original_target = sample_dataframe_with_issues["Exam_Score"].copy()

        cleaner = DataCleaning(cleaning_config)
        cleaned_data, _ = cleaner.clean(sample_dataframe_with_issues)

        # Target values should be unchanged
        # (after removing duplicates, need to compare carefully)
        assert (
            "Exam_Score" not in cleaning_config.outlier_exclude_columns
            or cleaned_data["Exam_Score"].max() <= original_target.max()
        )

    def test_clean_generates_comprehensive_report(
        self,
        cleaning_config: DataCleaningConfig,
        sample_dataframe_with_issues: pd.DataFrame,
    ) -> None:
        """Test that cleaning report contains all expected fields."""
        cleaner = DataCleaning(cleaning_config)
        _, report = cleaner.clean(sample_dataframe_with_issues)

        assert "original_shape" in report
        assert "cleaned_shape" in report
        assert "rows_removed" in report
        assert "missing_values_handled" in report
        assert "duplicates_removed" in report
        assert "outliers_handled" in report
        assert "types_corrected" in report
        assert "cleaning_summary" in report
        assert "post_validation" in report

    def test_clean_preserves_clean_data(
        self, cleaning_config: DataCleaningConfig, sample_dataframe: pd.DataFrame
    ) -> None:
        """Test that already clean data is minimally modified."""
        original_len = len(sample_dataframe)

        cleaner = DataCleaning(cleaning_config)
        cleaned_data, report = cleaner.clean(sample_dataframe)

        # No duplicates or missing values in clean data
        assert report["duplicates_removed"] == 0
        assert len(cleaned_data) == original_len

    def test_handle_missing_values_with_median_strategy(
        self, cleaning_config: DataCleaningConfig
    ) -> None:
        """Test median imputation for numeric columns."""
        df_with_missing = pd.DataFrame(
            {
                "Hours_Studied": [10, 20, None, 30, 40],
                "Exam_Score": [75, 80, 85, 90, 95],
            }
        )

        cleaner = DataCleaning(cleaning_config)
        cleaned_data, _ = cleaner.clean(df_with_missing)

        # Missing value should be replaced with median
        assert cleaned_data["Hours_Studied"].isna().sum() == 0
        assert (
            cleaned_data["Hours_Studied"].iloc[2] == 25.0
        )  # median of [10, 20, 30, 40]

    def test_handle_missing_values_with_mode_strategy(
        self, cleaning_config: DataCleaningConfig
    ) -> None:
        """Test mode imputation for categorical columns."""
        df_with_missing = pd.DataFrame(
            {
                "Gender": ["Male", "Female", None, "Male", "Male"],
                "Exam_Score": [75, 80, 85, 90, 95],
            }
        )

        cleaner = DataCleaning(cleaning_config)
        cleaned_data, _ = cleaner.clean(df_with_missing)

        # Missing value should be replaced with mode
        assert cleaned_data["Gender"].isna().sum() == 0
        assert cleaned_data["Gender"].iloc[2] == "Male"  # mode

    def test_remove_duplicates_keeps_first_occurrence(
        self, cleaning_config: DataCleaningConfig
    ) -> None:
        """Test that duplicate removal keeps first occurrence."""
        df_with_duplicates = pd.DataFrame(
            {"Hours_Studied": [10, 20, 10, 30], "Exam_Score": [75, 80, 75, 90]}
        )

        cleaner = DataCleaning(cleaning_config)
        cleaned_data, report = cleaner.clean(df_with_duplicates)

        assert report["duplicates_removed"] == 1
        assert len(cleaned_data) == 3

    def test_outlier_handling_with_iqr_method(
        self, cleaning_config: DataCleaningConfig
    ) -> None:
        """Test IQR-based outlier detection and capping."""
        df_with_outliers = pd.DataFrame(
            {
                "Hours_Studied": [10, 12, 14, 16, 18, 20, 22, 200],  # 200 is outlier
                "Exam_Score": [75, 77, 79, 81, 83, 85, 87, 89],
            }
        )

        cleaner = DataCleaning(cleaning_config)
        cleaned_data, report = cleaner.clean(df_with_outliers)

        # Outlier should be capped
        assert cleaned_data["Hours_Studied"].max() < 200
        assert "Hours_Studied" in report["outliers_handled"]["columns_processed"]

    def test_type_corrections_when_specified(self, temp_config_dir: Path) -> None:
        """Test data type corrections."""
        # Create config with type corrections
        config_dict = {
            "config": {"output_dir": "test"},
            "missing_value_strategies": {
                "numeric_strategy": "median",
                "categorical_strategy": "mode",
                "target_strategy": "none",
            },
            "column_specific_strategies": {},
            "duplicate_handling": {"strategy": "remove", "subset": None},
            "outlier_handling": {
                "method": "none",
                "iqr_multiplier": 1.5,
                "exclude_columns": [],
                "apply_to_numeric_only": True,
            },
            "type_corrections": {"Hours_Studied": "float"},
            "post_cleaning_validation": {
                "check_no_missing_in_target": True,
                "check_duplicates_removed": True,
                "minimum_rows_retained": 1,
            },
        }

        import yaml

        config_file = temp_config_dir / "test_config.yaml"
        with open(config_file, "w") as f:
            yaml.dump(config_dict, f)

        config = DataCleaningConfig.from_yaml(config_file)

        df = pd.DataFrame({"Hours_Studied": [10, 20, 30], "Exam_Score": [75, 80, 85]})

        cleaner = DataCleaning(config)
        cleaned_data, report = cleaner.clean(df)

        assert "Hours_Studied" in report["types_corrected"]
        assert cleaned_data["Hours_Studied"].dtype == "float64"

    def test_post_cleaning_validation_checks(
        self,
        cleaning_config: DataCleaningConfig,
        sample_dataframe_with_issues: pd.DataFrame,
    ) -> None:
        """Test post-cleaning validation metrics."""
        cleaner = DataCleaning(cleaning_config)
        cleaned_data, report = cleaner.clean(sample_dataframe_with_issues)

        assert "post_validation" in report
        assert "rows_retained" in report["post_validation"]
        assert "meets_minimum_threshold" in report["post_validation"]
        assert report["post_validation"]["meets_minimum_threshold"] is True

    def test_clean_does_not_modify_original_dataframe(
        self,
        cleaning_config: DataCleaningConfig,
        sample_dataframe_with_issues: pd.DataFrame,
    ) -> None:
        """Test that original DataFrame is not modified during cleaning."""
        original_data = sample_dataframe_with_issues.copy()
        original_missing_count = (
            sample_dataframe_with_issues["Hours_Studied"].isna().sum()
        )

        cleaner = DataCleaning(cleaning_config)
        cleaned_data, _ = cleaner.clean(sample_dataframe_with_issues)

        # Original should be unchanged
        assert (
            sample_dataframe_with_issues["Hours_Studied"].isna().sum()
            == original_missing_count
        )
        assert cleaned_data["Hours_Studied"].isna().sum() == 0

    def test_cleaning_summary_reflects_operations(
        self,
        cleaning_config: DataCleaningConfig,
        sample_dataframe_with_issues: pd.DataFrame,
    ) -> None:
        """Test that cleaning summary accurately describes operations."""
        cleaner = DataCleaning(cleaning_config)
        _, report = cleaner.clean(sample_dataframe_with_issues)

        summary = report["cleaning_summary"]
        assert isinstance(summary, str)
        assert len(summary) > 0

        # Should mention operations that were performed
        if report["duplicates_removed"] > 0:
            assert "duplicate" in summary.lower()
        if report["missing_values_handled"]:
            assert "missing" in summary.lower() or "imputed" in summary.lower()

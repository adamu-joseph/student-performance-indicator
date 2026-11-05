"""Tests for data validation component."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from components.data_validation import DataValidationConfig, DataValidation


class TestDataValidationConfig:
    """Tests for DataValidationConfig class."""

    def test_from_yaml_loads_valid_config(self, data_validation_config_file: Path) -> None:
        """Test loading a valid YAML configuration."""
        config = DataValidationConfig.from_yaml(data_validation_config_file)

        assert config.target_column == 'Exam_Score'
        assert 'Hours_Studied' in config.numeric_columns
        assert 'Gender' in config.categorical_columns
        assert config.max_missing_pct == 5.0
        assert config.min_row_count == 5

    def test_from_yaml_parses_expected_categories(self, data_validation_config_file: Path) -> None:
        """Test that expected categories are parsed correctly."""
        config = DataValidationConfig.from_yaml(data_validation_config_file)

        assert 'Gender' in config.expected_categories
        assert 'Male' in config.expected_categories['Gender']
        assert 'Female' in config.expected_categories['Gender']

    def test_from_yaml_parses_numeric_ranges(self, data_validation_config_file: Path) -> None:
        """Test that numeric ranges are parsed correctly."""
        config = DataValidationConfig.from_yaml(data_validation_config_file)

        assert 'Hours_Studied' in config.numeric_ranges
        assert config.numeric_ranges['Hours_Studied'] == (1, 44)
        assert config.numeric_ranges['Exam_Score'] == (55, 101)

    def test_from_yaml_raises_error_for_nonexistent_file(self) -> None:
        """Test that loading nonexistent config file raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            DataValidationConfig.from_yaml("nonexistent_config.yaml")

    def test_from_yaml_raises_error_for_invalid_yaml(self, temp_config_dir: Path) -> None:
        """Test that invalid YAML raises ValueError."""
        invalid_config = temp_config_dir / "invalid.yaml"
        invalid_config.write_text("invalid: yaml: [content")

        with pytest.raises(ValueError, match="Invalid validation YAML"):
            DataValidationConfig.from_yaml(invalid_config)

    def test_config_is_frozen(self, data_validation_config_file: Path) -> None:
        """Test that DataValidationConfig is immutable (frozen)."""
        config = DataValidationConfig.from_yaml(data_validation_config_file)

        with pytest.raises(Exception):
            config.target_column = "New_Target"


class TestDataValidation:
    """Tests for DataValidation class."""

    @pytest.fixture
    def validation_config(self, data_validation_config_file: Path) -> DataValidationConfig:
        """Fixture providing validation configuration."""
        return DataValidationConfig.from_yaml(data_validation_config_file)

    def test_validate_returns_report_dict(
        self,
        validation_config: DataValidationConfig,
        sample_dataframe: pd.DataFrame
    ) -> None:
        """Test that validate returns a dict report."""
        validator = DataValidation(validation_config)
        output_dir, report = validator.validate(sample_dataframe)

        assert isinstance(report, dict)
        assert 'passed' in report
        assert 'row_count' in report
        assert 'schema' in report
        assert 'missing_values' in report
        assert 'numeric_ranges' in report
        assert 'categorical_values' in report
        assert 'target' in report

    def test_validate_passes_for_valid_data(
        self,
        validation_config: DataValidationConfig,
        sample_dataframe: pd.DataFrame
    ) -> None:
        """Test that validation passes for valid data."""
        validator = DataValidation(validation_config)
        _, report = validator.validate(sample_dataframe)

        assert report['passed'] is True
        assert report['row_count']['passed'] is True
        assert report['schema']['passed'] is True
        assert report['target']['passed'] is True

    def test_validate_row_count_fails_for_insufficient_rows(
        self,
        validation_config: DataValidationConfig
    ) -> None:
        """Test row count validation fails with too few rows."""
        # Create tiny dataframe
        small_df = pd.DataFrame({
            'Exam_Score': [75, 80]
        })

        validator = DataValidation(validation_config)
        _, report = validator.validate(small_df)

        assert report['row_count']['passed'] is False
        assert report['row_count']['row_count'] < validation_config.min_row_count

    def test_validate_schema_fails_for_missing_columns(
        self,
        validation_config: DataValidationConfig
    ) -> None:
        """Test schema validation fails when required columns are missing."""
        # DataFrame missing required columns
        incomplete_df = pd.DataFrame({
            'Exam_Score': [75, 80, 85, 90, 95, 88, 92, 78, 82, 86]
        })

        validator = DataValidation(validation_config)
        _, report = validator.validate(incomplete_df)

        assert report['schema']['passed'] is False
        assert len(report['schema']['missing_columns']) > 0

    def test_validate_schema_detects_type_issues(
        self,
        validation_config: DataValidationConfig,
        sample_dataframe: pd.DataFrame
    ) -> None:
        """Test schema validation detects incorrect data types."""
        # Convert numeric column to string
        bad_df = sample_dataframe.copy()
        bad_df['Hours_Studied'] = bad_df['Hours_Studied'].astype(str)

        validator = DataValidation(validation_config)
        _, report = validator.validate(bad_df)

        assert report['schema']['passed'] is False
        assert len(report['schema']['type_issues']) > 0

    def test_validate_missing_values_fails_for_high_missing_pct(
        self,
        validation_config: DataValidationConfig,
        sample_dataframe: pd.DataFrame
    ) -> None:
        """Test missing values validation fails when threshold exceeded."""
        # Create dataframe with high missing percentage
        df_with_missing = sample_dataframe.copy()
        df_with_missing.loc[0:7, 'Hours_Studied'] = None  # 80% missing

        validator = DataValidation(validation_config)
        _, report = validator.validate(df_with_missing)

        assert report['missing_values']['passed'] is False
        assert 'Hours_Studied' in report['missing_values']['threshold_violations']

    def test_validate_numeric_ranges_detects_violations(
        self,
        validation_config: DataValidationConfig,
        sample_dataframe: pd.DataFrame
    ) -> None:
        """Test numeric range validation detects out-of-range values."""
        # Add out-of-range value
        df_with_outlier = sample_dataframe.copy()
        df_with_outlier.loc[0, 'Hours_Studied'] = 500  # Way above expected range

        validator = DataValidation(validation_config)
        _, report = validator.validate(df_with_outlier)

        assert report['numeric_ranges']['passed'] is False
        assert 'Hours_Studied' in report['numeric_ranges']['violations']

    def test_validate_categorical_values_detects_unexpected_categories(
        self,
        validation_config: DataValidationConfig,
        sample_dataframe: pd.DataFrame
    ) -> None:
        """Test categorical validation detects unexpected category values."""
        # Add unexpected category
        df_with_bad_cat = sample_dataframe.copy()
        df_with_bad_cat.loc[0, 'Gender'] = 'Unknown'

        validator = DataValidation(validation_config)
        _, report = validator.validate(df_with_bad_cat)

        assert report['categorical_values']['passed'] is False
        assert 'Gender' in report['categorical_values']['violations']

    def test_validate_target_fails_for_missing_target(
        self,
        validation_config: DataValidationConfig,
        sample_dataframe: pd.DataFrame
    ) -> None:
        """Test target validation fails when target has missing values."""
        # Add missing values to target
        df_bad_target = sample_dataframe.copy()
        df_bad_target.loc[0, 'Exam_Score'] = None

        validator = DataValidation(validation_config)
        _, report = validator.validate(df_bad_target)

        assert report['target']['passed'] is False
        assert report['target']['missing_count'] > 0

    def test_validate_target_fails_for_non_numeric_target(
        self,
        validation_config: DataValidationConfig,
        sample_dataframe: pd.DataFrame
    ) -> None:
        """Test target validation fails for non-numeric target column."""
        # Convert target to string
        df_bad_target = sample_dataframe.copy()
        df_bad_target['Exam_Score'] = df_bad_target['Exam_Score'].astype(str)

        validator = DataValidation(validation_config)
        _, report = validator.validate(df_bad_target)

        assert report['target']['passed'] is False
        assert report['target']['is_numeric'] is False

    def test_validate_overall_passes_only_when_all_checks_pass(
        self,
        validation_config: DataValidationConfig,
        sample_dataframe: pd.DataFrame
    ) -> None:
        """Test that overall pass requires all individual checks to pass."""
        # Valid data - should pass
        validator = DataValidation(validation_config)
        _, report1 = validator.validate(sample_dataframe)
        assert report1['passed'] is True

        # Invalid data - should fail
        bad_df = sample_dataframe.copy()
        bad_df.loc[0, 'Exam_Score'] = None  # Fail target check
        _, report2 = validator.validate(bad_df)
        assert report2['passed'] is False

    def test_validate_handles_extra_columns_gracefully(
        self,
        validation_config: DataValidationConfig,
        sample_dataframe: pd.DataFrame
    ) -> None:
        """Test validation handles extra columns that aren't in schema."""
        df_extra = sample_dataframe.copy()
        df_extra['Extra_Column'] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

        validator = DataValidation(validation_config)
        _, report = validator.validate(df_extra)

        # Should still pass validation
        assert 'Extra_Column' in report['schema']['extra_columns']
        # Extra columns don't cause failure
        assert report['schema']['passed'] is True

    def test_validate_empty_dataframe(
        self,
        validation_config: DataValidationConfig
    ) -> None:
        """Test validation of empty DataFrame."""
        empty_df = pd.DataFrame()

        validator = DataValidation(validation_config)
        _, report = validator.validate(empty_df)

        assert report['passed'] is False
        assert report['row_count']['passed'] is False
        assert report['schema']['passed'] is False

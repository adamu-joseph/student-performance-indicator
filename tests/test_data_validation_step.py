"""Tests for data validation ZenML steps."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from components.data_validation import DataValidationConfig, DataValidation
from steps.data_validation_step import (
    data_validation_config_step,
    data_validation_check_step,
    save_validation_report_step
)


class TestDataValidationConfigStep:
    """Tests for data_validation_config_step."""

    def test_loads_config_successfully(self, data_validation_config_file: Path) -> None:
        """Test successful configuration loading."""
        config = data_validation_config_step(config_path=str(data_validation_config_file))

        assert isinstance(config, DataValidationConfig)
        assert config.target_column == 'Exam_Score'
        assert config.max_missing_pct == 5.0

    def test_raises_error_for_missing_file(self) -> None:
        """Test error handling for missing config file."""
        with pytest.raises(FileNotFoundError):
            data_validation_config_step(config_path="nonexistent.yaml")

    def test_raises_error_for_invalid_yaml(self, temp_config_dir: Path) -> None:
        """Test error handling for invalid YAML."""
        invalid_file = temp_config_dir / "invalid.yaml"
        invalid_file.write_text("invalid: [yaml")

        with pytest.raises(ValueError):
            data_validation_config_step(config_path=str(invalid_file))

    def test_loads_all_required_fields(self, data_validation_config_file: Path) -> None:
        """Test that all required config fields are loaded."""
        config = data_validation_config_step(config_path=str(data_validation_config_file))

        assert hasattr(config, 'target_column')
        assert hasattr(config, 'numeric_columns')
        assert hasattr(config, 'categorical_columns')
        assert hasattr(config, 'expected_categories')
        assert hasattr(config, 'max_missing_pct')
        assert hasattr(config, 'min_row_count')
        assert hasattr(config, 'numeric_ranges')


class TestDataValidationCheckStep:
    """Tests for data_validation_check_step."""

    @pytest.fixture
    def validation_config(self, data_validation_config_file: Path) -> DataValidationConfig:
        """Fixture providing validation configuration."""
        return DataValidationConfig.from_yaml(data_validation_config_file)

    def test_validates_data_successfully(
        self,
        validation_config: DataValidationConfig,
        sample_dataframe: pd.DataFrame
    ) -> None:
        """Test successful data validation."""
        output_dir, report = data_validation_check_step(
            config=validation_config,
            data=sample_dataframe
        )

        assert isinstance(report, dict)
        assert report['passed'] is True
        assert 'row_count' in report
        assert 'schema' in report

    def test_returns_validation_report_dict(
        self,
        validation_config: DataValidationConfig,
        sample_dataframe: pd.DataFrame
    ) -> None:
        """Test that validation report is returned as dict."""
        _, report = data_validation_check_step(
            config=validation_config,
            data=sample_dataframe
        )

        assert isinstance(report, dict)
        assert 'passed' in report
        assert 'missing_values' in report
        assert 'numeric_ranges' in report
        assert 'categorical_values' in report
        assert 'target' in report

    def test_raises_error_when_validation_fails(
        self,
        validation_config: DataValidationConfig
    ) -> None:
        """Test that ValueError is raised when validation fails."""
        # Create invalid data (too few rows)
        invalid_df = pd.DataFrame({
            'Exam_Score': [75, 80]
        })

        with pytest.raises(ValueError, match="Data validation failed"):
            data_validation_check_step(
                config=validation_config,
                data=invalid_df
            )

    def test_validation_passes_for_valid_data(
        self,
        validation_config: DataValidationConfig,
        sample_dataframe: pd.DataFrame
    ) -> None:
        """Test validation passes for valid data."""
        _, report = data_validation_check_step(
            config=validation_config,
            data=sample_dataframe
        )

        assert report['passed'] is True
        assert report['row_count']['passed'] is True
        assert report['schema']['passed'] is True
        assert report['target']['passed'] is True

    def test_identifies_missing_columns(
        self,
        validation_config: DataValidationConfig
    ) -> None:
        """Test that missing columns are identified and cause failure."""
        incomplete_df = pd.DataFrame({
            'Exam_Score': [75, 80, 85, 90, 95, 88, 92, 78, 82, 86]
        })

        with pytest.raises(ValueError, match="Data validation failed"):
            data_validation_check_step(
                config=validation_config,
                data=incomplete_df
            )

    def test_identifies_type_mismatches(
        self,
        validation_config: DataValidationConfig,
        sample_dataframe: pd.DataFrame
    ) -> None:
        """Test that type mismatches are identified."""
        bad_type_df = sample_dataframe.copy()
        bad_type_df['Hours_Studied'] = bad_type_df['Hours_Studied'].astype(str)

        with pytest.raises(ValueError, match="Data validation failed"):
            data_validation_check_step(
                config=validation_config,
                data=bad_type_df
            )

    def test_identifies_target_issues(
        self,
        validation_config: DataValidationConfig,
        sample_dataframe: pd.DataFrame
    ) -> None:
        """Test that target column issues are identified."""
        bad_target_df = sample_dataframe.copy()
        bad_target_df.loc[0, 'Exam_Score'] = None

        with pytest.raises(ValueError, match="Data validation failed"):
            data_validation_check_step(
                config=validation_config,
                data=bad_target_df
            )

    def test_handles_edge_case_minimum_rows(
        self,
        validation_config: DataValidationConfig,
        sample_dataframe: pd.DataFrame
    ) -> None:
        """Test validation with exactly minimum required rows."""
        # Take exactly min_row_count rows
        min_df = sample_dataframe.head(validation_config.min_row_count)

        _, report = data_validation_check_step(
            config=validation_config,
            data=min_df
        )

        assert report['row_count']['passed'] is True
        assert report['row_count']['row_count'] == validation_config.min_row_count


class TestSaveValidationReportStep:
    """Tests for save_validation_report_step."""

    @pytest.fixture
    def sample_validation_report(self) -> dict:
        """Fixture providing sample validation report."""
        return {
            'passed': True,
            'row_count': {'passed': True, 'row_count': 10, 'minimum_required': 5},
            'schema': {'passed': True, 'missing_columns': [], 'extra_columns': [], 'type_issues': []},
            'missing_values': {'passed': True, 'columns_with_missing': {}, 'threshold_violations': {}},
            'numeric_ranges': {'passed': True, 'violations': {}},
            'categorical_values': {'passed': True, 'violations': {}},
            'target': {'passed': True, 'missing_count': 0, 'is_numeric': True, 'min': 65, 'max': 95}
        }

    def test_saves_report_to_json(
        self,
        sample_validation_report: dict,
        tmp_path: Path
    ) -> None:
        """Test that report is saved to JSON file."""
        output_dir = tmp_path / "validation"

        report_path = save_validation_report_step(
            validation_report=sample_validation_report,
            output_dir=str(output_dir)
        )

        assert report_path.exists()
        assert report_path.suffix == '.json'
        assert report_path.parent == output_dir

    def test_saves_valid_json_content(
        self,
        sample_validation_report: dict,
        tmp_path: Path
    ) -> None:
        """Test that saved JSON content is valid and correct."""
        output_dir = tmp_path / "validation"

        report_path = save_validation_report_step(
            validation_report=sample_validation_report,
            output_dir=str(output_dir)
        )

        with open(report_path, 'r') as f:
            saved_report = json.load(f)

        assert saved_report['passed'] is True
        assert saved_report['row_count']['row_count'] == 10
        assert saved_report['target']['is_numeric'] is True

    def test_creates_output_directory_if_not_exists(
        self,
        sample_validation_report: dict,
        tmp_path: Path
    ) -> None:
        """Test that output directory is created if it doesn't exist."""
        output_dir = tmp_path / "new" / "nested" / "directory"

        report_path = save_validation_report_step(
            validation_report=sample_validation_report,
            output_dir=str(output_dir)
        )

        assert output_dir.exists()
        assert report_path.exists()

    def test_uses_default_path_when_none_provided(
        self,
        sample_validation_report: dict
    ) -> None:
        """Test that default output path is used when None provided."""
        report_path = save_validation_report_step(
            validation_report=sample_validation_report,
            output_dir=None
        )

        assert report_path.exists()
        assert 'validation' in str(report_path.parent)

    def test_overwrites_existing_report(
        self,
        sample_validation_report: dict,
        tmp_path: Path
    ) -> None:
        """Test that existing report is overwritten."""
        output_dir = tmp_path / "validation"
        output_dir.mkdir(parents=True)
        report_file = output_dir / "validation_report.json"

        # Write initial content
        report_file.write_text('{"old": "content"}')

        # Save new report
        report_path = save_validation_report_step(
            validation_report=sample_validation_report,
            output_dir=str(output_dir)
        )

        # Verify new content
        with open(report_path, 'r') as f:
            saved_report = json.load(f)

        assert 'passed' in saved_report
        assert 'old' not in saved_report


class TestDataValidationPipelineIntegration:
    """Integration tests for data validation pipeline steps."""

    def test_full_validation_pipeline_flow(
        self,
        data_validation_config_file: Path,
        sample_dataframe: pd.DataFrame,
        tmp_path: Path
    ) -> None:
        """Test complete flow of all validation steps together."""
        # Step 1: Load configuration
        config = data_validation_config_step(config_path=str(data_validation_config_file))

        # Step 2: Validate data
        output_dir, validation_report = data_validation_check_step(
            config=config,
            data=sample_dataframe
        )

        # Step 3: Save report
        report_path = save_validation_report_step(
            validation_report=validation_report,
            output_dir=str(tmp_path / "validation")
        )

        # Verify full pipeline results
        assert isinstance(config, DataValidationConfig)
        assert validation_report['passed'] is True
        assert report_path.exists()

        # Verify saved report content
        with open(report_path, 'r') as f:
            saved_report = json.load(f)
        assert saved_report['passed'] is True

    def test_pipeline_fails_gracefully_with_invalid_data(
        self,
        data_validation_config_file: Path
    ) -> None:
        """Test that pipeline fails appropriately with invalid data."""
        config = data_validation_config_step(config_path=str(data_validation_config_file))

        # Invalid data (too few rows)
        invalid_df = pd.DataFrame({'Exam_Score': [75, 80]})

        with pytest.raises(ValueError, match="Data validation failed"):
            data_validation_check_step(
                config=config,
                data=invalid_df
            )

    def test_pipeline_handles_various_data_issues(
        self,
        data_validation_config_file: Path,
        sample_dataframe: pd.DataFrame
    ) -> None:
        """Test pipeline identifies various data quality issues."""
        config = data_validation_config_step(config_path=str(data_validation_config_file))

        # Test 1: Missing target values
        df1 = sample_dataframe.copy()
        df1.loc[0, 'Exam_Score'] = None
        with pytest.raises(ValueError):
            data_validation_check_step(config=config, data=df1)

        # Test 2: Type mismatch
        df2 = sample_dataframe.copy()
        df2['Hours_Studied'] = df2['Hours_Studied'].astype(str)
        with pytest.raises(ValueError):
            data_validation_check_step(config=config, data=df2)

        # Test 3: Unexpected category
        df3 = sample_dataframe.copy()
        df3.loc[0, 'Gender'] = 'Unknown'
        with pytest.raises(ValueError):
            data_validation_check_step(config=config, data=df3)

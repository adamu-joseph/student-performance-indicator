"""Tests for data cleaning ZenML steps."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from components.data_cleaning import DataCleaningConfig, DataCleaning
from steps.data_cleaning_step import (
    data_cleaning_config_step,
    data_cleaning_step,
    save_cleaning_report_step
)


class TestDataCleaningConfigStep:
    """Tests for data_cleaning_config_step."""

    def test_loads_config_successfully(self, data_cleaning_config_file: Path) -> None:
        """Test successful configuration loading."""
        config = data_cleaning_config_step(config_path=str(data_cleaning_config_file))

        assert isinstance(config, DataCleaningConfig)
        assert config.numeric_strategy == 'median'
        assert config.categorical_strategy == 'mode'
        assert config.outlier_method == 'cap'

    def test_raises_error_for_missing_file(self) -> None:
        """Test error handling for missing config file."""
        with pytest.raises(FileNotFoundError):
            data_cleaning_config_step(config_path="nonexistent.yaml")

    def test_raises_error_for_invalid_yaml(self, temp_config_dir: Path) -> None:
        """Test error handling for invalid YAML."""
        invalid_file = temp_config_dir / "invalid.yaml"
        invalid_file.write_text("invalid: [yaml")

        with pytest.raises(ValueError):
            data_cleaning_config_step(config_path=str(invalid_file))

    def test_uses_default_path_when_none_provided(self) -> None:
        """Test that default config path is used when None provided."""
        # This will fail if default file doesn't exist, which is expected
        with pytest.raises(FileNotFoundError):
            data_cleaning_config_step(config_path=None)

    def test_loads_all_required_fields(self, data_cleaning_config_file: Path) -> None:
        """Test that all required config fields are loaded."""
        config = data_cleaning_config_step(config_path=str(data_cleaning_config_file))

        assert hasattr(config, 'numeric_strategy')
        assert hasattr(config, 'categorical_strategy')
        assert hasattr(config, 'duplicate_strategy')
        assert hasattr(config, 'outlier_method')
        assert hasattr(config, 'iqr_multiplier')
        assert hasattr(config, 'minimum_rows_retained')


class TestDataCleaningStep:
    """Tests for data_cleaning_step."""

    @pytest.fixture
    def cleaning_config(self, data_cleaning_config_file: Path) -> DataCleaningConfig:
        """Fixture providing cleaning configuration."""
        return DataCleaningConfig.from_yaml(data_cleaning_config_file)

    def test_cleans_data_successfully(
        self,
        cleaning_config: DataCleaningConfig,
        sample_dataframe_with_issues: pd.DataFrame
    ) -> None:
        """Test successful data cleaning."""
        cleaned_data, report = data_cleaning_step(
            config=cleaning_config,
            data=sample_dataframe_with_issues
        )

        assert isinstance(cleaned_data, pd.DataFrame)
        assert isinstance(report, dict)
        assert len(cleaned_data) > 0

    def test_returns_cleaned_dataframe_and_report(
        self,
        cleaning_config: DataCleaningConfig,
        sample_dataframe_with_issues: pd.DataFrame
    ) -> None:
        """Test that both cleaned data and report are returned."""
        cleaned_data, report = data_cleaning_step(
            config=cleaning_config,
            data=sample_dataframe_with_issues
        )

        assert isinstance(cleaned_data, pd.DataFrame)
        assert isinstance(report, dict)
        assert 'original_shape' in report
        assert 'cleaned_shape' in report
        assert 'cleaning_summary' in report

    def test_handles_missing_values(
        self,
        cleaning_config: DataCleaningConfig,
        sample_dataframe_with_issues: pd.DataFrame
    ) -> None:
        """Test that missing values are handled."""
        original_missing = sample_dataframe_with_issues.isna().sum().sum()

        cleaned_data, report = data_cleaning_step(
            config=cleaning_config,
            data=sample_dataframe_with_issues
        )

        cleaned_missing = cleaned_data.isna().sum().sum()
        assert cleaned_missing < original_missing
        assert 'missing_values_handled' in report

    def test_removes_duplicates(
        self,
        cleaning_config: DataCleaningConfig,
        sample_dataframe_with_issues: pd.DataFrame
    ) -> None:
        """Test that duplicates are removed."""
        original_len = len(sample_dataframe_with_issues)

        cleaned_data, report = data_cleaning_step(
            config=cleaning_config,
            data=sample_dataframe_with_issues
        )

        assert len(cleaned_data) < original_len
        assert report['duplicates_removed'] > 0

    def test_handles_outliers(
        self,
        cleaning_config: DataCleaningConfig,
        sample_dataframe_with_issues: pd.DataFrame
    ) -> None:
        """Test that outliers are handled."""
        cleaned_data, report = data_cleaning_step(
            config=cleaning_config,
            data=sample_dataframe_with_issues
        )

        assert 'outliers_handled' in report
        assert report['outliers_handled']['method'] == 'cap'
        # Extreme outlier (200 in Hours_Studied) should be capped
        assert cleaned_data['Hours_Studied'].max() < 200

    def test_raises_error_for_insufficient_data_after_cleaning(
        self,
        cleaning_config: DataCleaningConfig
    ) -> None:
        """Test that error is raised if too few rows remain after cleaning."""
        # Create tiny dataset that will fall below minimum threshold
        tiny_df = pd.DataFrame({
            'Hours_Studied': [10, 10],  # Duplicates will be removed
            'Exam_Score': [75, 75]
        })

        with pytest.raises(ValueError, match="Insufficient data after cleaning"):
            data_cleaning_step(
                config=cleaning_config,
                data=tiny_df
            )

    def test_preserves_data_quality(
        self,
        cleaning_config: DataCleaningConfig,
        sample_dataframe_with_issues: pd.DataFrame
    ) -> None:
        """Test that cleaned data maintains quality standards."""
        cleaned_data, report = data_cleaning_step(
            config=cleaning_config,
            data=sample_dataframe_with_issues
        )

        # Post-cleaning validation should pass
        assert report['post_validation']['meets_minimum_threshold'] is True
        assert report['post_validation']['rows_retained'] >= cleaning_config.minimum_rows_retained

    def test_handles_clean_data_gracefully(
        self,
        cleaning_config: DataCleaningConfig,
        sample_dataframe: pd.DataFrame
    ) -> None:
        """Test that already clean data is processed without issues."""
        original_len = len(sample_dataframe)

        cleaned_data, report = data_cleaning_step(
            config=cleaning_config,
            data=sample_dataframe
        )

        assert len(cleaned_data) == original_len
        assert report['duplicates_removed'] == 0

    def test_logs_cleaning_statistics(
        self,
        cleaning_config: DataCleaningConfig,
        sample_dataframe_with_issues: pd.DataFrame
    ) -> None:
        """Test that cleaning statistics are properly logged in report."""
        cleaned_data, report = data_cleaning_step(
            config=cleaning_config,
            data=sample_dataframe_with_issues
        )

        assert report['rows_removed'] >= 0
        assert 'cleaning_summary' in report
        assert len(report['cleaning_summary']) > 0


class TestSaveCleaningReportStep:
    """Tests for save_cleaning_report_step."""

    @pytest.fixture
    def sample_cleaning_report(self) -> dict:
        """Fixture providing sample cleaning report."""
        return {
            'output_dir': 'artifacts/reports/cleaning',
            'original_shape': (12, 20),
            'cleaned_shape': (11, 20),
            'rows_removed': 1,
            'missing_values_handled': {
                'Hours_Studied': {'strategy': 'median', 'missing_count': 2, 'imputed': 2},
                'Parental_Involvement': {'strategy': 'mode', 'missing_count': 1, 'imputed': 1}
            },
            'duplicates_removed': 1,
            'outliers_handled': {
                'method': 'cap',
                'columns_processed': {
                    'Hours_Studied': {'method': 'cap', 'count': 1, 'lower_bound': 5.0, 'upper_bound': 30.0}
                }
            },
            'types_corrected': {},
            'cleaning_summary': '3 missing values imputed; 1 duplicate rows removed; 1 outliers handled',
            'post_validation': {
                'rows_retained': 11,
                'meets_minimum_threshold': True
            }
        }

    def test_saves_report_to_json(
        self,
        sample_cleaning_report: dict,
        tmp_path: Path
    ) -> None:
        """Test that report is saved to JSON file."""
        output_dir = tmp_path / "cleaning"

        report_path = save_cleaning_report_step(
            cleaning_report=sample_cleaning_report,
            output_dir=str(output_dir)
        )

        assert report_path.exists()
        assert report_path.suffix == '.json'
        assert report_path.parent == output_dir

    def test_saves_valid_json_content(
        self,
        sample_cleaning_report: dict,
        tmp_path: Path
    ) -> None:
        """Test that saved JSON content is valid and correct."""
        output_dir = tmp_path / "cleaning"

        report_path = save_cleaning_report_step(
            cleaning_report=sample_cleaning_report,
            output_dir=str(output_dir)
        )

        with open(report_path, 'r') as f:
            saved_report = json.load(f)

        assert saved_report['rows_removed'] == 1
        assert saved_report['duplicates_removed'] == 1
        assert 'cleaning_summary' in saved_report

    def test_creates_output_directory_if_not_exists(
        self,
        sample_cleaning_report: dict,
        tmp_path: Path
    ) -> None:
        """Test that output directory is created if it doesn't exist."""
        output_dir = tmp_path / "new" / "nested" / "directory"

        report_path = save_cleaning_report_step(
            cleaning_report=sample_cleaning_report,
            output_dir=str(output_dir)
        )

        assert output_dir.exists()
        assert report_path.exists()

    def test_uses_report_output_dir_when_none_provided(
        self,
        sample_cleaning_report: dict
    ) -> None:
        """Test that report's output_dir is used when None provided."""
        report_path = save_cleaning_report_step(
            cleaning_report=sample_cleaning_report,
            output_dir=None
        )

        assert report_path.exists()
        assert 'cleaning' in str(report_path.parent)

    def test_overwrites_existing_report(
        self,
        sample_cleaning_report: dict,
        tmp_path: Path
    ) -> None:
        """Test that existing report is overwritten."""
        output_dir = tmp_path / "cleaning"
        output_dir.mkdir(parents=True)
        report_file = output_dir / "cleaning_report.json"

        # Write initial content
        report_file.write_text('{"old": "content"}')

        # Save new report
        report_path = save_cleaning_report_step(
            cleaning_report=sample_cleaning_report,
            output_dir=str(output_dir)
        )

        # Verify new content
        with open(report_path, 'r') as f:
            saved_report = json.load(f)

        assert 'rows_removed' in saved_report
        assert 'old' not in saved_report


class TestDataCleaningPipelineIntegration:
    """Integration tests for data cleaning pipeline steps."""

    def test_full_cleaning_pipeline_flow(
        self,
        data_cleaning_config_file: Path,
        sample_dataframe_with_issues: pd.DataFrame,
        tmp_path: Path
    ) -> None:
        """Test complete flow of all cleaning steps together."""
        # Step 1: Load configuration
        config = data_cleaning_config_step(config_path=str(data_cleaning_config_file))

        # Step 2: Clean data
        cleaned_data, cleaning_report = data_cleaning_step(
            config=config,
            data=sample_dataframe_with_issues
        )

        # Step 3: Save report
        report_path = save_cleaning_report_step(
            cleaning_report=cleaning_report,
            output_dir=str(tmp_path / "cleaning")
        )

        # Verify full pipeline results
        assert isinstance(config, DataCleaningConfig)
        assert isinstance(cleaned_data, pd.DataFrame)
        assert len(cleaned_data) > 0
        assert report_path.exists()

        # Verify saved report content
        with open(report_path, 'r') as f:
            saved_report = json.load(f)
        assert saved_report['duplicates_removed'] > 0

    def test_pipeline_improves_data_quality(
        self,
        data_cleaning_config_file: Path,
        sample_dataframe_with_issues: pd.DataFrame
    ) -> None:
        """Test that pipeline improves overall data quality."""
        config = data_cleaning_config_step(config_path=str(data_cleaning_config_file))

        # Measure data quality before cleaning
        original_missing = sample_dataframe_with_issues.isna().sum().sum()
        original_duplicates = sample_dataframe_with_issues.duplicated().sum()

        # Clean data
        cleaned_data, report = data_cleaning_step(
            config=config,
            data=sample_dataframe_with_issues
        )

        # Measure data quality after cleaning
        cleaned_missing = cleaned_data.isna().sum().sum()
        cleaned_duplicates = cleaned_data.duplicated().sum()

        # Quality should improve
        assert cleaned_missing < original_missing
        assert cleaned_duplicates < original_duplicates

    def test_pipeline_handles_various_data_issues(
        self,
        data_cleaning_config_file: Path
    ) -> None:
        """Test pipeline handles different types of data issues."""
        config = data_cleaning_config_step(config_path=str(data_cleaning_config_file))

        # Test 1: Missing values only
        df1 = pd.DataFrame({
            'Hours_Studied': [10, None, 30, 40, 50, 60, 70, 80, 90, 100],
            'Exam_Score': [75, 80, 85, 90, 95, 88, 92, 78, 82, 86]
        })
        cleaned1, report1 = data_cleaning_step(config=config, data=df1)
        assert cleaned1['Hours_Studied'].isna().sum() == 0

        # Test 2: Duplicates only
        df2 = pd.DataFrame({
            'Hours_Studied': [10, 20, 10, 40, 50, 60, 70, 80, 90, 100],
            'Exam_Score': [75, 80, 75, 90, 95, 88, 92, 78, 82, 86]
        })
        cleaned2, report2 = data_cleaning_step(config=config, data=df2)
        assert report2['duplicates_removed'] > 0

        # Test 3: Outliers only
        df3 = pd.DataFrame({
            'Hours_Studied': [10, 20, 30, 40, 50, 60, 70, 80, 90, 500],
            'Exam_Score': [75, 80, 85, 90, 95, 88, 92, 78, 82, 86]
        })
        cleaned3, report3 = data_cleaning_step(config=config, data=df3)
        assert cleaned3['Hours_Studied'].max() < 500

    def test_pipeline_integration_with_validation_output(
        self,
        data_cleaning_config_file: Path,
        sample_dataframe: pd.DataFrame
    ) -> None:
        """Test that cleaning step integrates well with validation step output."""
        # Simulate data coming from validation step (already validated)
        config = data_cleaning_config_step(config_path=str(data_cleaning_config_file))

        # Clean the validated data
        cleaned_data, report = data_cleaning_step(
            config=config,
            data=sample_dataframe
        )

        # Should process without errors
        assert isinstance(cleaned_data, pd.DataFrame)
        assert len(cleaned_data) > 0
        assert report['post_validation']['meets_minimum_threshold'] is True

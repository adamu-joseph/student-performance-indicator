"""Tests for data ingestion ZenML steps."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd
import pytest

from components.data_ingestion import DataIngestionConfig, DataIngestion
from steps.data_ingestion_step import (
    data_ingestion_config_step,
    data_acquisition_step,
    collect_metadata_step
)


class TestDataIngestionConfigStep:
    """Tests for data_ingestion_config_step."""

    def test_loads_config_successfully(self, data_ingestion_config_file: Path) -> None:
        """Test successful configuration loading."""
        config = data_ingestion_config_step(config_path=str(data_ingestion_config_file))

        assert isinstance(config, DataIngestionConfig)
        assert config.source == 'device'
        assert config.dataset_version == '1.0.0'

    def test_raises_error_for_missing_file(self) -> None:
        """Test error handling for missing config file."""
        with pytest.raises(FileNotFoundError):
            data_ingestion_config_step(config_path="nonexistent.yaml")

    def test_raises_error_for_invalid_yaml(self, temp_config_dir: Path) -> None:
        """Test error handling for invalid YAML."""
        invalid_file = temp_config_dir / "invalid.yaml"
        invalid_file.write_text("invalid: [yaml")

        with pytest.raises(ValueError):
            data_ingestion_config_step(config_path=str(invalid_file))

    def test_uses_default_path_when_none_provided(self) -> None:
        """Test that default config path is used when None provided."""
        # This will fail if default file doesn't exist, which is expected
        with pytest.raises(FileNotFoundError):
            data_ingestion_config_step(config_path=None)


class TestDataAcquisitionStep:
    """Tests for data_acquisition_step."""

    def test_acquires_data_successfully(self, sample_csv_file: Path) -> None:
        """Test successful data acquisition."""
        config = DataIngestionConfig(
            source='device',
            input_path=str(sample_csv_file),
            dataset_version='1.0.0',
            request_timeout=30,
            supported_file_types=('.csv',),
            target_column='Exam_Score',
            dtype_target='int'
        )

        ingestion_obj, data = data_acquisition_step(config=config)

        assert isinstance(ingestion_obj, DataIngestion)
        assert isinstance(data, pd.DataFrame)
        assert len(data) > 0
        assert 'Exam_Score' in data.columns

    def test_returns_dataingestion_object(self, sample_csv_file: Path) -> None:
        """Test that DataIngestion object is returned."""
        config = DataIngestionConfig(
            source='device',
            input_path=str(sample_csv_file),
            dataset_version='1.0.0',
            request_timeout=30,
            supported_file_types=('.csv',),
            target_column='Exam_Score',
            dtype_target='int'
        )

        ingestion_obj, _ = data_acquisition_step(config=config)

        assert isinstance(ingestion_obj, DataIngestion)
        assert ingestion_obj.config == config

    def test_raises_error_for_invalid_source(self, sample_csv_file: Path) -> None:
        """Test error handling for invalid data source."""
        config = DataIngestionConfig(
            source='cloud',
            input_path=str(sample_csv_file),
            dataset_version='1.0.0',
            request_timeout=30,
            supported_file_types=('.csv',),
            target_column='Exam_Score',
            dtype_target='int'
        )

        with pytest.raises(ValueError, match="Only 'device' source is supported"):
            data_acquisition_step(config=config)

    def test_raises_error_for_unsupported_file_type(self) -> None:
        """Test error handling for unsupported file types."""
        config = DataIngestionConfig(
            source='device',
            input_path='data.txt',
            dataset_version='1.0.0',
            request_timeout=30,
            supported_file_types=('.csv',),
            target_column='Exam_Score',
            dtype_target='int'
        )

        with pytest.raises(ValueError, match="Unsupported file type"):
            data_acquisition_step(config=config)

    def test_raises_error_for_missing_file(self) -> None:
        """Test error handling for missing data file."""
        config = DataIngestionConfig(
            source='device',
            input_path='nonexistent.csv',
            dataset_version='1.0.0',
            request_timeout=30,
            supported_file_types=('.csv',),
            target_column='Exam_Score',
            dtype_target='int'
        )

        with pytest.raises(FileNotFoundError):
            data_acquisition_step(config=config)


class TestCollectMetadataStep:
    """Tests for collect_metadata_step."""

    def test_collects_metadata_successfully(self, sample_csv_file: Path) -> None:
        """Test successful metadata collection."""
        config = DataIngestionConfig(
            source='device',
            input_path=str(sample_csv_file),
            dataset_version='1.0.0',
            request_timeout=30,
            supported_file_types=('.csv',),
            target_column='Exam_Score',
            dtype_target='int'
        )
        ingestion_obj = DataIngestion(config)

        metadata = collect_metadata_step(ingestion_object=ingestion_obj)

        assert isinstance(metadata, dict)
        assert 'source' in metadata
        assert 'dataset_version' in metadata
        assert 'target_column' in metadata
        assert 'input_path' in metadata

    def test_metadata_contains_correct_values(self, sample_csv_file: Path) -> None:
        """Test that metadata contains correct configuration values."""
        config = DataIngestionConfig(
            source='device',
            input_path=str(sample_csv_file),
            dataset_version='2.0.0',
            request_timeout=30,
            supported_file_types=('.csv',),
            target_column='Exam_Score',
            dtype_target='int'
        )
        ingestion_obj = DataIngestion(config)

        metadata = collect_metadata_step(ingestion_object=ingestion_obj)

        assert metadata['source'] == 'device'
        assert metadata['dataset_version'] == '2.0.0'
        assert metadata['target_column'] == 'Exam_Score'
        assert str(sample_csv_file) in metadata['input_path']

    def test_metadata_includes_dtype_target(self, sample_csv_file: Path) -> None:
        """Test that metadata includes target data type."""
        config = DataIngestionConfig(
            source='device',
            input_path=str(sample_csv_file),
            dataset_version='1.0.0',
            request_timeout=30,
            supported_file_types=('.csv',),
            target_column='Exam_Score',
            dtype_target='float'
        )
        ingestion_obj = DataIngestion(config)

        metadata = collect_metadata_step(ingestion_object=ingestion_obj)

        assert 'dtype_target' in metadata
        assert metadata['dtype_target'] == 'float'


class TestDataIngestionPipelineIntegration:
    """Integration tests for data ingestion pipeline steps."""

    def test_full_ingestion_pipeline_flow(
        self,
        data_ingestion_config_file: Path,
        sample_csv_file: Path
    ) -> None:
        """Test complete flow of all ingestion steps together."""
        # Step 1: Load configuration
        config = data_ingestion_config_step(config_path=str(data_ingestion_config_file))

        # Update config to point to test file
        config = DataIngestionConfig(
            source=config.source,
            input_path=str(sample_csv_file),
            dataset_version=config.dataset_version,
            request_timeout=config.request_timeout,
            supported_file_types=config.supported_file_types,
            target_column=config.target_column,
            dtype_target=config.dtype_target
        )

        # Step 2: Acquire data
        ingestion_obj, data = data_acquisition_step(config=config)

        # Step 3: Collect metadata
        metadata = collect_metadata_step(ingestion_object=ingestion_obj)

        # Verify full pipeline results
        assert isinstance(config, DataIngestionConfig)
        assert isinstance(data, pd.DataFrame)
        assert isinstance(metadata, dict)
        assert len(data) > 0
        assert metadata['target_column'] == 'Exam_Score'
        assert metadata['dataset_version'] == '1.0.0'

    def test_pipeline_handles_large_dataset(self, temp_data_dir: Path) -> None:
        """Test ingestion pipeline with larger dataset."""
        # Create larger test dataset
        large_data = pd.DataFrame({
            'Hours_Studied': list(range(1000)),
            'Exam_Score': list(range(1000))
        })
        large_csv = temp_data_dir / "large_data.csv"
        large_data.to_csv(large_csv, index=False)

        config = DataIngestionConfig(
            source='device',
            input_path=str(large_csv),
            dataset_version='1.0.0',
            request_timeout=30,
            supported_file_types=('.csv',),
            target_column='Exam_Score',
            dtype_target='int'
        )

        ingestion_obj, data = data_acquisition_step(config=config)
        metadata = collect_metadata_step(ingestion_object=ingestion_obj)

        assert len(data) == 1000
        assert isinstance(metadata, dict)

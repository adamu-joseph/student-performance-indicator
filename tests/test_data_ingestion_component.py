"""Tests for data ingestion component."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from student_perform.components.data_ingestion import DataIngestion, DataIngestionConfig
from student_perform.utils.logger import get_logger

LOGGER = get_logger()


class TestDataIngestionConfig:
    """Tests for DataIngestionConfig class."""

    def test_from_yaml_raises_error_for_nonexistent_file(self) -> None:
        """Test that loading nonexistent config file raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError, match="configuration file not found"):
            DataIngestionConfig.from_yaml("nonexistent_config.yaml", LOGGER)

    def test_from_yaml_raises_error_for_invalid_yaml(
        self, temp_config_dir: Path
    ) -> None:
        """Test that invalid YAML raises ValueError."""
        invalid_config = temp_config_dir / "invalid.yaml"
        invalid_config.write_text("invalid: yaml: content: [")

        with pytest.raises(ValueError, match="Invalid data ingestion file"):
            DataIngestionConfig.from_yaml(invalid_config, LOGGER)

    def test_from_yaml_raises_error_for_missing_required_fields(
        self, temp_config_dir: Path
    ) -> None:
        """Test that missing required fields raises appropriate error."""
        incomplete_config = temp_config_dir / "incomplete.yaml"
        incomplete_config.write_text("config:\n  source: device")

        with pytest.raises(
            ValueError, match="Missing data ingestion configuration values"
        ):
            DataIngestionConfig.from_yaml(incomplete_config, LOGGER)


class TestDataIngestion:
    """Tests for DataIngestion class."""

    def test_ingest_csv_file_success(self, sample_csv_file: Path) -> None:
        """Test successful CSV file ingestion."""
        # Create config that points to the test file
        config = DataIngestionConfig(
            source="device",
            input_path=sample_csv_file,
            dataset_version="1.0.0",
            supported_file_types=(".csv",),
            target_column="Exam_Score",
            dtype_target="int",
        )

        ingestion = DataIngestion(config, LOGGER)
        data = ingestion.acquire_data()

        assert isinstance(data, pd.DataFrame)
        assert len(data) == 10
        assert "Exam_Score" in data.columns
        assert "Hours_Studied" in data.columns

    def test_ingest_raises_error_for_unsupported_file_type(self) -> None:
        """Test that unsupported file types raise ValueError."""
        config = DataIngestionConfig(
            source="device",
            input_path=Path("data.txt"),
            dataset_version="1.0.0",
            supported_file_types=(".csv",),
            target_column="Exam_Score",
            dtype_target="int",
        )

        ingestion = DataIngestion(config, LOGGER)

        with pytest.raises(ValueError, match="Unsupported input file type"):
            ingestion.acquire_data()

    def test_ingest_raises_error_for_nonexistent_file(self) -> None:
        """Test that nonexistent file raises FileNotFoundError."""
        config = DataIngestionConfig(
            source="device",
            input_path=Path("nonexistent.csv"),
            dataset_version="1.0.0",
            supported_file_types=(".csv",),
            target_column="Exam_Score",
            dtype_target="int",
        )

        ingestion = DataIngestion(config, LOGGER)

        with pytest.raises(FileNotFoundError):
            ingestion.acquire_data()

    def test_ingest_validates_source_is_device(self, sample_csv_file: Path) -> None:
        """Test that non-device source raises error."""
        config = DataIngestionConfig(
            source="cloud",
            input_path=sample_csv_file,
            dataset_version="1.0.0",
            supported_file_types=(".csv",),
            target_column="Exam_Score",
            dtype_target="int",
        )

        ingestion = DataIngestion(config, LOGGER)

        with pytest.raises(ValueError, match="Only 'device' source is supported"):
            ingestion.acquire_data()

    def test_get_metadata_returns_correct_info(self, sample_csv_file: Path) -> None:
        """Test that metadata extraction works correctly."""
        config = DataIngestionConfig(
            source="device",
            input_path=sample_csv_file,
            dataset_version="1.0.0",
            supported_file_types=(".csv",),
            target_column="Exam_Score",
            dtype_target="int",
        )

        ingestion = DataIngestion(config, LOGGER)
        metadata = ingestion.collect_metadata()

        assert metadata["source"] == "device"
        assert metadata["dataset_version"] == "1.0.0"
        assert metadata["target_column"] == "Exam_Score"
        assert metadata["input_path"] == str(sample_csv_file)

    def test_ingest_handles_empty_csv(self, temp_data_dir: Path) -> None:
        """Test handling of empty CSV file."""
        empty_csv = temp_data_dir / "empty.csv"
        empty_csv.write_text("col1,col2\n")  # Header only

        config = DataIngestionConfig(
            source="device",
            input_path=empty_csv,
            dataset_version="1.0.0",
            supported_file_types=(".csv",),
            target_column="col1",
            dtype_target="int",
        )

        ingestion = DataIngestion(config, LOGGER)
        data = ingestion.acquire_data()

        assert isinstance(data, pd.DataFrame)
        assert len(data) == 0
        assert "col1" in data.columns

    def test_ingest_preserves_data_types(self, sample_csv_file: Path) -> None:
        """Test that data types are preserved during ingestion."""
        config = DataIngestionConfig(
            source="device",
            input_path=sample_csv_file,
            dataset_version="1.0.0",
            supported_file_types=(".csv",),
            target_column="Exam_Score",
            dtype_target="int",
        )

        ingestion = DataIngestion(config, LOGGER)
        data = ingestion.acquire_data()

        # Numeric columns should be numeric
        assert pd.api.types.is_numeric_dtype(data["Hours_Studied"])
        assert pd.api.types.is_numeric_dtype(data["Exam_Score"])

        assert pd.api.types.is_string_dtype(data["Gender"])

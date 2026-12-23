"""Shared pytest fixtures for testing data pipeline components."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))


@pytest.fixture
def sample_dataframe() -> pd.DataFrame:
    """Create a sample DataFrame mimicking student performance data."""
    return pd.DataFrame(
        {
            "Hours_Studied": [10, 20, 15, 8, 12, 18, 22, 14, 16, 11],
            "Attendance": [85, 90, 88, 75, 92, 95, 87, 89, 91, 86],
            "Sleep_Hours": [7, 8, 6, 5, 7, 8, 9, 7, 6, 7],
            "Previous_Scores": [75, 85, 80, 70, 88, 92, 78, 82, 86, 79],
            "Tutoring_Sessions": [2, 3, 1, 0, 4, 5, 2, 3, 4, 1],
            "Physical_Activity": [3, 4, 2, 1, 3, 5, 4, 3, 2, 3],
            "Parental_Involvement": [
                "Low",
                "High",
                "Medium",
                "Low",
                "High",
                "High",
                "Medium",
                "High",
                "Medium",
                "Low",
            ],
            "Access_to_Resources": [
                "Medium",
                "High",
                "Medium",
                "Low",
                "High",
                "High",
                "Medium",
                "High",
                "Medium",
                "Low",
            ],
            "Extracurricular_Activities": [
                "No",
                "Yes",
                "Yes",
                "No",
                "Yes",
                "Yes",
                "No",
                "Yes",
                "Yes",
                "No",
            ],
            "Motivation_Level": [
                "Medium",
                "High",
                "Medium",
                "Low",
                "High",
                "High",
                "Medium",
                "High",
                "Medium",
                "Low",
            ],
            "Internet_Access": [
                "Yes",
                "Yes",
                "Yes",
                "No",
                "Yes",
                "Yes",
                "Yes",
                "Yes",
                "Yes",
                "No",
            ],
            "Family_Income": [
                "Medium",
                "High",
                "Medium",
                "Low",
                "High",
                "High",
                "Medium",
                "High",
                "Medium",
                "Low",
            ],
            "Teacher_Quality": [
                "Medium",
                "High",
                "High",
                "Low",
                "High",
                "High",
                "Medium",
                "High",
                "High",
                "Medium",
            ],
            "School_Type": [
                "Public",
                "Private",
                "Public",
                "Public",
                "Private",
                "Private",
                "Public",
                "Private",
                "Public",
                "Public",
            ],
            "Peer_Influence": [
                "Neutral",
                "Positive",
                "Positive",
                "Negative",
                "Positive",
                "Positive",
                "Neutral",
                "Positive",
                "Positive",
                "Neutral",
            ],
            "Learning_Disabilities": [
                "No",
                "No",
                "No",
                "Yes",
                "No",
                "No",
                "Yes",
                "No",
                "No",
                "Yes",
            ],
            "Parental_Education_Level": [
                "College",
                "Postgraduate",
                "College",
                "High School",
                "Postgraduate",
                "Postgraduate",
                "College",
                "Postgraduate",
                "College",
                "High School",
            ],
            "Distance_from_Home": [
                "Near",
                "Moderate",
                "Near",
                "Far",
                "Moderate",
                "Near",
                "Moderate",
                "Near",
                "Moderate",
                "Far",
            ],
            "Gender": [
                "Male",
                "Female",
                "Male",
                "Female",
                "Male",
                "Female",
                "Male",
                "Female",
                "Male",
                "Female",
            ],
            "Exam_Score": [75, 88, 82, 65, 90, 95, 78, 85, 87, 72],
        }
    )


@pytest.fixture
def sample_dataframe_with_issues() -> pd.DataFrame:
    """Create a DataFrame with data quality issues for testing cleaning."""
    data = pd.DataFrame(
        {
            "Hours_Studied": [
                10,
                20,
                None,
                8,
                12,
                18,
                22,
                14,
                16,
                11,
                200,
            ],  # Missing + outlier
            "Attendance": [85, 90, 88, 75, 92, 95, 87, 89, 91, 86, 50],
            "Sleep_Hours": [7, 8, None, 5, 7, 8, 9, 7, 6, 7, 15],  # Missing + outlier
            "Previous_Scores": [75, 85, 80, 70, 88, 92, 78, 82, 86, 79, 100],
            "Tutoring_Sessions": [2, 3, 1, 0, 4, 5, 2, 3, 4, 1, 0],
            "Physical_Activity": [3, 4, 2, 1, 3, 5, 4, 3, 2, 3, 1],
            "Parental_Involvement": [
                "Low",
                "High",
                None,
                "Low",
                "High",
                "High",
                "Medium",
                "High",
                "Medium",
                "Low",
                "Low",
            ],
            "Access_to_Resources": [
                "Medium",
                "High",
                "Medium",
                "Low",
                "High",
                "High",
                "Medium",
                "High",
                "Medium",
                "Low",
                "Medium",
            ],
            "Extracurricular_Activities": [
                "No",
                "Yes",
                "Yes",
                "No",
                "Yes",
                "Yes",
                "No",
                "Yes",
                "Yes",
                "No",
                "No",
            ],
            "Motivation_Level": [
                "Medium",
                "High",
                "Medium",
                "Low",
                "High",
                "High",
                "Medium",
                "High",
                "Medium",
                "Low",
                "Low",
            ],
            "Internet_Access": [
                "Yes",
                "Yes",
                "Yes",
                "No",
                "Yes",
                "Yes",
                "Yes",
                "Yes",
                "Yes",
                "No",
                "Yes",
            ],
            "Family_Income": [
                "Medium",
                "High",
                "Medium",
                "Low",
                "High",
                "High",
                "Medium",
                "High",
                "Medium",
                "Low",
                "Low",
            ],
            "Teacher_Quality": [
                "Medium",
                "High",
                "High",
                "Low",
                "High",
                "High",
                "Medium",
                "High",
                "High",
                "Medium",
                "Low",
            ],
            "School_Type": [
                "Public",
                "Private",
                "Public",
                "Public",
                "Private",
                "Private",
                "Public",
                "Private",
                "Public",
                "Public",
                "Public",
            ],
            "Peer_Influence": [
                "Neutral",
                "Positive",
                "Positive",
                "Negative",
                "Positive",
                "Positive",
                "Neutral",
                "Positive",
                "Positive",
                "Neutral",
                "Neutral",
            ],
            "Learning_Disabilities": [
                "No",
                "No",
                "No",
                "Yes",
                "No",
                "No",
                "Yes",
                "No",
                "No",
                "Yes",
                "No",
            ],
            "Parental_Education_Level": [
                "College",
                "Postgraduate",
                "College",
                "High School",
                "Postgraduate",
                "Postgraduate",
                "College",
                "Postgraduate",
                "College",
                "High School",
                "College",
            ],
            "Distance_from_Home": [
                "Near",
                "Moderate",
                "Near",
                "Far",
                "Moderate",
                "Near",
                "Moderate",
                "Near",
                "Moderate",
                "Far",
                "Near",
            ],
            "Gender": [
                "Male",
                "Female",
                "Male",
                "Female",
                "Male",
                "Female",
                "Male",
                "Female",
                "Male",
                "Female",
                "Male",
            ],
            "Exam_Score": [75, 88, 82, 65, 90, 95, 78, 85, 87, 72, 80],
        }
    )
    # Add a duplicate row
    data = pd.concat([data, data.iloc[[0]]], ignore_index=True)
    return data


@pytest.fixture
def temp_config_dir(tmp_path: Path) -> Path:
    """Create a temporary directory for config files."""
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    return config_dir


@pytest.fixture
def temp_data_dir(tmp_path: Path) -> Path:
    """Create a temporary directory for data files."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    return data_dir


@pytest.fixture
def sample_csv_file(temp_data_dir: Path, sample_dataframe: pd.DataFrame) -> Path:
    """Create a temporary CSV file with sample data."""
    csv_path = temp_data_dir / "test_data.csv"
    sample_dataframe.to_csv(csv_path, index=False)
    return csv_path


@pytest.fixture
def data_ingestion_config_dict() -> dict[str, Any]:
    """Sample data ingestion configuration dictionary."""
    return {
        "config": {
            "source": "device",
            "input_path": "artifacts/data/raw/dataset.csv",
            "dataset_version": "1.0.0",
            "request_timeout": 30,
            "supported_file_types": [".csv"],
            "target_column": "Exam_Score",
            "type": "int",
        }
    }


@pytest.fixture
def data_ingestion_config_file(
    temp_config_dir: Path, data_ingestion_config_dict: dict
) -> Path:
    """Create a temporary data ingestion config YAML file."""
    config_path = temp_config_dir / "data_ingestion_config.yaml"
    with open(config_path, "w") as f:
        yaml.dump(data_ingestion_config_dict, f)
    return config_path


@pytest.fixture
def data_validation_config_dict() -> dict[str, Any]:
    """Sample data validation configuration dictionary."""
    return {
        "config": {"output_dir": "artifacts/reports/validation"},
        "schema": {
            "target_column": "Exam_Score",
            "numeric_columns": [
                "Hours_Studied",
                "Attendance",
                "Sleep_Hours",
                "Previous_Scores",
                "Tutoring_Sessions",
                "Physical_Activity",
            ],
            "categorical_columns": [
                "Parental_Involvement",
                "Access_to_Resources",
                "Extracurricular_Activities",
                "Motivation_Level",
                "Internet_Access",
                "Family_Income",
                "Teacher_Quality",
                "School_Type",
                "Peer_Influence",
                "Learning_Disabilities",
                "Parental_Education_Level",
                "Distance_from_Home",
                "Gender",
            ],
            "expected_categories": {
                "Parental_Involvement": ["Low", "Medium", "High"],
                "Access_to_Resources": ["Low", "Medium", "High"],
                "Extracurricular_Activities": ["No", "Yes"],
                "Motivation_Level": ["Low", "Medium", "High"],
                "Internet_Access": ["No", "Yes"],
                "Family_Income": ["Low", "Medium", "High"],
                "Teacher_Quality": ["Low", "Medium", "High"],
                "School_Type": ["Private", "Public"],
                "Peer_Influence": ["Negative", "Neutral", "Positive"],
                "Learning_Disabilities": ["No", "Yes"],
                "Parental_Education_Level": ["High School", "College", "Postgraduate"],
                "Distance_from_Home": ["Far", "Moderate", "Near"],
                "Gender": ["Female", "Male"],
            },
        },
        "thresholds": {
            "max_missing_pct": 5.0,
            "min_row_count": 5,
            "numeric_ranges": {
                "Hours_Studied": [1, 44],
                "Attendance": [60, 100],
                "Sleep_Hours": [4, 10],
                "Previous_Scores": [50, 100],
                "Tutoring_Sessions": [0, 8],
                "Physical_Activity": [0, 6],
                "Exam_Score": [55, 101],
            },
        },
    }


@pytest.fixture
def data_validation_config_file(
    temp_config_dir: Path, data_validation_config_dict: dict
) -> Path:
    """Create a temporary data validation config YAML file."""
    config_path = temp_config_dir / "data_validation_config.yaml"
    with open(config_path, "w") as f:
        yaml.dump(data_validation_config_dict, f)
    return config_path


@pytest.fixture
def data_cleaning_config_dict() -> dict[str, Any]:
    """Sample data cleaning configuration dictionary."""
    return {
        "config": {"output_dir": "artifacts/reports/cleaning"},
        "missing_value_strategies": {
            "numeric_strategy": "median",
            "categorical_strategy": "mode",
            "target_strategy": "none",
        },
        "column_specific_strategies": {},
        "duplicate_handling": {"strategy": "remove", "subset": None},
        "outlier_handling": {
            "method": "cap",
            "iqr_multiplier": 1.5,
            "exclude_columns": ["Exam_Score"],
            "apply_to_numeric_only": True,
        },
        "type_corrections": {},
        "post_cleaning_validation": {
            "check_no_missing_in_target": True,
            "check_duplicates_removed": True,
            "minimum_rows_retained": 5,
        },
    }


@pytest.fixture
def data_cleaning_config_file(
    temp_config_dir: Path, data_cleaning_config_dict: dict
) -> Path:
    """Create a temporary data cleaning config YAML file."""
    config_path = temp_config_dir / "data_cleaning_config.yaml"
    with open(config_path, "w") as f:
        yaml.dump(data_cleaning_config_dict, f)
    return config_path

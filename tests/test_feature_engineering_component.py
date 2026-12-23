"""Tests for feature engineering preprocessing."""

from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest

from student_perform.components.feature_engineering import (
    FeatureEngineering,
    FeatureEngineeringConfig,
)


def test_yaml_binary_categories_remain_strings() -> None:
    config_path = (
        Path(__file__).parents[1] / "config" / "feature_engineering_config.yaml"
    )

    config = FeatureEngineeringConfig.from_yaml(config_path, Mock())

    assert config.binary_mappings["Extracurricular_Activities"] == ["No", "Yes"]
    assert config.binary_mappings["Internet_Access"] == ["No", "Yes"]
    assert config.binary_mappings["Learning_Disabilities"] == ["No", "Yes"]


def test_tutoring_pipeline_defaults_to_disabled(tmp_path: Path) -> None:
    config_path = tmp_path / "feature_engineering_config.yaml"
    config_path.write_text(
        "config:\n"
        "  target_column: Exam_Score\n"
        "  test_size: 0.2\n"
        "  random_state: 42\n",
        encoding="utf-8",
    )

    config = FeatureEngineeringConfig.from_yaml(config_path, Mock())

    assert config.use_tutoring_pipeline is False


def test_tutoring_pipeline_config_rejects_non_boolean_value(tmp_path: Path) -> None:
    config_path = tmp_path / "feature_engineering_config.yaml"
    config_path.write_text(
        "config:\n"
        "  target_column: Exam_Score\n"
        "  test_size: 0.2\n"
        "  random_state: 42\n"
        "  use_tutoring_pipeline: 'false'\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="use_tutoring_pipeline must be a boolean"):
        FeatureEngineeringConfig.from_yaml(config_path, Mock())


def test_tutoring_pipeline_exposes_feature_names_out() -> None:
    config = FeatureEngineeringConfig(
        test_size=0.2,
        random_state=42,
        target_column="Exam_Score",
        use_tutoring_pipeline=True,
        ordinal_mappings={},
        nominal_mappings={},
        binary_mappings={},
        scaling_columns=("Tutoring_Sessions",),
        scaling_method="RobustScaler",
        missing_indicator_columns=(),
    )
    logger = Mock()
    feature_engineering = FeatureEngineering(config, logger)
    training_data = pd.DataFrame({"Tutoring_Sessions": [0, 1, 2, 3]})

    preprocessor = feature_engineering.build_preprocessor(training_data)
    preprocessor.fit(training_data)

    assert feature_engineering.get_feature_names(preprocessor) == [
        "tutoring__Tutoring_Sessions"
    ]
    logger.warning.assert_not_called()


def test_feature_name_extraction_handles_unsupported_transformer() -> None:
    config = FeatureEngineeringConfig(
        test_size=0.2,
        random_state=42,
        target_column="Exam_Score",
        use_tutoring_pipeline=False,
        ordinal_mappings={},
        nominal_mappings={},
        binary_mappings={},
        scaling_columns=("Tutoring_Sessions",),
        scaling_method="RobustScaler",
        missing_indicator_columns=(),
    )
    logger = Mock()
    feature_engineering = FeatureEngineering(config, logger)
    preprocessor = Mock()
    preprocessor.get_feature_names_out.side_effect = AttributeError(
        "Estimator log does not provide get_feature_names_out"
    )

    assert feature_engineering.get_feature_names(preprocessor) == []
    logger.warning.assert_called_once()

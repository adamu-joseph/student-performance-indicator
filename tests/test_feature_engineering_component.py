"""Tests for feature engineering preprocessing."""

from unittest.mock import Mock

import pandas as pd

from components.feature_engineering import (
    FeatureEngineering,
    FeatureEngineeringConfig,
)


def test_tutoring_pipeline_exposes_feature_names_out() -> None:
    config = FeatureEngineeringConfig(
        test_size=0.2,
        random_state=42,
        target_column="Exam_Score",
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

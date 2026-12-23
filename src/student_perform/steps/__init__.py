"""ZenML pipeline steps for the Student Performance Indicator project."""

from __future__ import annotations

from student_perform.steps.data_cleaning_step import (
    data_cleaning_config_step,
    data_cleaning_step,
    save_cleaning_report_step,
)
from student_perform.steps.data_ingestion_step import (
    collect_metadata_step,
    data_acquisition_step,
    data_ingestion_config_step,
)
from student_perform.steps.data_validation_step import (
    data_validation_check_step,
    data_validation_config_step,
    save_validation_report_step,
)
from student_perform.steps.feature_engineering_step import (
    feature_engineering_config_step,
    feature_engineering_step,
)
from student_perform.steps.model_evaluation_step import (
    model_evaluation_config_step,
    model_evaluation_step,
    save_evaluation_report_step,
)
from student_perform.steps.model_persistence_step import save_model_artifacts_step
from student_perform.steps.model_training_step import (
    model_training_config_step,
    model_training_step,
    save_training_report_step,
)

__all__ = [
    "data_ingestion_config_step",
    "data_acquisition_step",
    "collect_metadata_step",
    "data_validation_config_step",
    "data_validation_check_step",
    "save_validation_report_step",
    "data_cleaning_config_step",
    "data_cleaning_step",
    "save_cleaning_report_step",
    "feature_engineering_config_step",
    "feature_engineering_step",
    "model_training_config_step",
    "model_training_step",
    "save_training_report_step",
    "save_model_artifacts_step",
    "model_evaluation_config_step",
    "model_evaluation_step",
    "save_evaluation_report_step",
]

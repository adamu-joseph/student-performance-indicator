"""ZenML pipeline steps for the Student Performance Indicator project."""

from __future__ import annotations

from steps.data_ingestion_step import (data_ingestion_config_step, data_acquisition_step,
    data_cleaning_step, collect_metadata_step)
from steps.data_validation_step import data_validation_step
from steps.feature_engineering_step import feature_engineering_step
from steps.model_evaluation_step import model_evaluation_step
from steps.model_training_step import model_training_step

__all__ = [
    "data_ingestion_config_step",
    "data_acquisition_step",
    "data_cleaning_step",
    "collect_metadata_step",
    "data_validation_step",
    "feature_engineering_step",
    "model_training_step",
    "model_evaluation_step",
]

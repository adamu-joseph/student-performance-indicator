"""ML pipeline components for the Student Performance Indicator project."""

from __future__ import annotations

from student_perform.components.data_cleaning import DataCleaning, DataCleaningConfig
from student_perform.components.data_ingestion import DataIngestion, DataIngestionConfig
from student_perform.components.data_validation import (
    DataValidation,
    DataValidationConfig,
)
from student_perform.components.feature_engineering import (
    FeatureEngineering,
    FeatureEngineeringConfig,
)
from student_perform.components.model_evaluation import (
    ModelEvaluation,
    ModelEvaluationConfig,
)
from student_perform.components.model_trainer import ModelTrainer, ModelTrainingConfig

__all__ = [
    "DataIngestionConfig",
    "DataIngestion",
    "DataValidationConfig",
    "DataValidation",
    "DataCleaningConfig",
    "DataCleaning",
    "FeatureEngineeringConfig",
    "FeatureEngineering",
    "ModelTrainingConfig",
    "ModelTrainer",
    "ModelEvaluationConfig",
    "ModelEvaluation",
]

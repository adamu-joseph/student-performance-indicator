"""ML pipeline components for the Student Performance Indicator project."""

from __future__ import annotations

from importlib import import_module
from typing import Any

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

_EXPORT_MODULES = {
    "DataIngestionConfig": "data_ingestion",
    "DataIngestion": "data_ingestion",
    "DataValidationConfig": "data_validation",
    "DataValidation": "data_validation",
    "DataCleaningConfig": "data_cleaning",
    "DataCleaning": "data_cleaning",
    "FeatureEngineeringConfig": "feature_engineering",
    "FeatureEngineering": "feature_engineering",
    "ModelTrainingConfig": "model_trainer",
    "ModelTrainer": "model_trainer",
    "ModelEvaluationConfig": "model_evaluation",
    "ModelEvaluation": "model_evaluation",
}


def __getattr__(name: str) -> Any:
    module_name = _EXPORT_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    value = getattr(import_module(f"student_perform.components.{module_name}"), name)
    globals()[name] = value
    return value

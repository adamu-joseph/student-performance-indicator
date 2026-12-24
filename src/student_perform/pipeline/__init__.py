"""ML pipelines for the Student Performance Indicator project."""

from __future__ import annotations

from importlib import import_module
from typing import Any

from student_perform.pipeline.predict_pipeline import (
    PredictConfig,
    PredictionInputError,
    PredictionPipeline,
    PredictionResult,
    PredictionServiceNotReadyError,
)

__all__ = [
    "train_pipeline",
    "PredictConfig",
    "PredictionPipeline",
    "PredictionInputError",
    "PredictionServiceNotReadyError",
    "PredictionResult",
]


def __getattr__(name: str) -> Any:
    if name == "train_pipeline":
        train_pipeline = import_module(
            "student_perform.pipeline.train_pipeline"
        ).train_pipeline
        globals()[name] = train_pipeline
        return train_pipeline
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

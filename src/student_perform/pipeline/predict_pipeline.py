"""Inference pipeline for predicting a student's end-of-semester grade."""

from __future__ import annotations

import hashlib
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Literal, TypedDict

import numpy as np
import pandas as pd

from student_perform.components.data_validation import DataValidationConfig
from student_perform.utils.logger import ProjectLogger
from student_perform.utils.utils import ConfigUtils, load_object

# ============== Errors =================


class PredictionInputError(Exception):
    """Raised when a prediction request does not match model input requirements."""


class PredictionServiceNotReadyError(Exception):
    """Raised when prediction artifacts have not been initialized.
    Raised on unknown Errors at Runtime"""


class PredictionConfigPathsError(Exception):
    """Raised when the prediction configuration paths is invalid."""


class PredictionConfigsError(Exception):
    """Raised when the prediction configurations is invalid."""


class ModelArtifactsLoadError(Exception):
    """Raised when the model artifacts are not able to load"""


class ModelArtifactsFeaturesError(Exception):
    """Raised when the model artifacts features are not compatible"""


class PreprocessorFeatureError(Exception):
    """Raised when the features in the preprocessor do not meet requirements"""


# ============== Data Structures =================


class ModelMetadata(TypedDict):
    """Public identity fields for the loaded model artifacts."""

    name: str
    version: str


class PredictionResult(TypedDict):
    """Structured result returned by a successful prediction."""

    prediction_id: str
    status: Literal["success", "failed"]
    predicted_grade: float
    model: ModelMetadata


# ============== Configuration =================


@dataclass(frozen=True)
class PredictConfig:
    expected_features: tuple[str, ...]
    numeric_bounds: dict[str, tuple[float, float]]
    use_numeric_bounds: bool
    logger: ClassVar[ProjectLogger | None] = None

    @classmethod
    def from_yaml(
        cls,
        logger: ProjectLogger,
        prediction_config_path: Path | str,
        validation_config_path: Path | str,
    ) -> PredictConfig:
        """Build prediction schema and bounds from data validation settings."""

        if cls.logger is None:
            cls.logger = logger

        validation_path = Path(validation_config_path)
        prediction_path = Path(prediction_config_path)

        # Validate configuration
        try:
            validation_passed = False
            ConfigUtils.validate_config_path(
                validation_path,
                cls.logger,
                log_message="Validation config not found",
                error_message="Validation config not found",
            )
            validation_passed = True
            ConfigUtils.validate_config_path(
                prediction_path,
                cls.logger,
                log_message="Prediction config not found",
                error_message="Prediction config not found",
            )

        except Exception as exc:
            if validation_passed:
                cls.logger.error(
                    f"Invalid prediction config path: {prediction_config_path}"
                )
            else:
                cls.logger.error(
                    f"Invalid validation config path: {validation_config_path}"
                )
            raise PredictionConfigPathsError(
                "Prediction or validation config path is invalid"
            ) from exc

        # Load configuration
        try:
            validation_passed = False
            validation_config = DataValidationConfig.from_yaml(
                validation_path, cls.logger
            )
            validation_passed = True
            prediction_config = ConfigUtils.load_yaml(
                prediction_path,
                cls.logger,
                log_message="Failed to parse prediction YAML",
                error_message="Invalid prediction YAML",
            )

        except Exception as exc:
            if validation_passed:
                cls.logger.error(
                    f"Failed to load prediction config from {prediction_config_path}: {exc}"
                )
            cls.logger.error(
                f"Failed to load validation config from {validation_config_path}: {exc}"
            )
            raise PredictionConfigsError(
                "Failed to load prediction or validation configs"
            ) from exc

        # Get specific configuration
        try:
            expected_features_passed = False
            expected_features = (
                *validation_config.numeric_columns,
                *validation_config.categorical_columns,
            )
            expected_features_passed = True
            numeric_bounds = {
                column: tuple(validation_config.numeric_ranges[column])
                for column in validation_config.numeric_columns
                if column in validation_config.numeric_ranges
                and column != validation_config.target_column
            }
        except Exception as exc:
            if expected_features_passed:
                cls.logger.error(
                    f"Failed to extract numeric bounds from validation config: {exc}"
                )
            else:
                cls.logger.error(
                    f"Failed to extract expected features from validation config: {exc}"
                )
            raise PredictionConfigsError(
                "Failed to extract expected features or numeric bounds"
            ) from exc

        try:
            use_numeric_bounds = bool(
                prediction_config.get("use_numeric_bounds", False)
            )
        except Exception as exc:
            cls.logger.error(
                f"Failed to extract 'use_numeric_bounds' from prediction config: {exc}"
            )
            raise PredictionConfigsError(
                "Failed to extract 'use_numeric_bounds' from prediction config"
            ) from exc

        return cls(
            expected_features=expected_features,
            numeric_bounds=numeric_bounds,
            use_numeric_bounds=use_numeric_bounds,
        )


class PredictionPipeline:
    """Load, validate, preprocess, and predict using fitted model artifacts."""

    def __init__(self, logger: ProjectLogger, config, artifact_dir: str | Path) -> None:

        self.logger = logger
        self.artifact_dir = Path(artifact_dir)
        self.config = config
        self.model: Any = None
        self.preprocessor: Any = None
        self.model_name: str | None = None
        self.model_version: str | None = None
        self.input_features: tuple[str, ...] = ()
        self.indicator_features: tuple[str, ...] = ()

    @property
    def is_ready(self) -> bool:
        """Whether compatible model and preprocessor artifacts are loaded."""
        return (
            self.model is not None
            and self.preprocessor is not None
            and self.model_version is not None
        )

    def initialize_artifacts(self) -> None:
        """Load and verify the model/preprocessor pair once during app startup."""
        model_path = self.artifact_dir / "model.pkl"
        preprocessor_path = self.artifact_dir / "preprocessor.pkl"
        self.logger.info(
            "Initializing prediction artifacts",
            model_path=str(model_path),
            preprocessor_path=str(preprocessor_path),
        )

        try:
            # load model artifacts into memory
            model = load_object(model_path)
            preprocessor = load_object(preprocessor_path)

            # confirm model artifacts are objects for prediction
            if not callable(getattr(model, "predict", None)):
                raise ModelArtifactsLoadError(
                    "Loaded model does not provide a predict method"
                )
            if not callable(getattr(preprocessor, "transform", None)):
                raise ModelArtifactsLoadError(
                    "Loaded preprocessor does not provide a transform method"
                )

            # Get feature counts for model and preprocessor
            model_feature_count = getattr(model, "n_features_in_", None)
            preprocessor_feature_names = getattr(
                preprocessor, "feature_names_in_", None
            )
            if model_feature_count is None or preprocessor_feature_names is None:
                raise ModelArtifactsLoadError(
                    "Model artifacts do not expose fitted feature metadata"
                )

            preprocessor_input_features = tuple(
                str(name) for name in preprocessor_feature_names
            )
            indicator_features = tuple(
                name
                for name in preprocessor_input_features
                if name.endswith("_missing")
            )

            # Validate input features against expected features
            input_features = tuple(
                name
                for name in preprocessor_input_features
                if name not in indicator_features
            )
            if set(input_features) != set(self.config.expected_features):
                raise PreprocessorFeatureError(
                    "Preprocessor input features do not match the prediction API schema"
                )

            # validate preprocessed features against model features
            transformed_feature_count = len(preprocessor.get_feature_names_out())
            if int(model_feature_count) != transformed_feature_count:
                raise ModelArtifactsFeaturesError(
                    "Model and preprocessor feature counts are incompatible: "
                    f"model expects {model_feature_count}, "
                    f"preprocessor produces {transformed_feature_count}"
                )

            # Digest model artifacts
            digest = hashlib.sha256()
            for path in (model_path, preprocessor_path):
                try:
                    with path.open("rb") as artifact_file:
                        for chunk in iter(lambda: artifact_file.read(1024 * 1024), b""):
                            digest.update(chunk)
                    digest.update(b"\0")
                except Exception as exc:
                    self.logger.critical(
                        "Failed to initialize prediction artifacts", error=str(exc)
                    )
                    raise PredictionServiceNotReadyError(exc) from exc

            self.model = model
            self.preprocessor = preprocessor
            self.model_name = type(model).__name__
            self.model_version = digest.hexdigest()[:12]
            self.input_features = input_features
            self.indicator_features = indicator_features
            self.logger.info(
                "Prediction artifacts initialized",
                model_name=self.model_name,
                model_version=self.model_version,
                input_feature_count=len(input_features),
                transformed_feature_count=transformed_feature_count,
            )
        except Exception as exc:
            self.logger.critical(
                "Prediction artifact initialization failed",
                model_path=str(model_path),
                preprocessor_path=str(preprocessor_path),
                error=str(exc),
            )
            raise PredictionServiceNotReadyError(exc) from exc

    def validate_prediction_input(
        self, student_data: Mapping[str, Any]
    ) -> pd.DataFrame:
        """Validate one record and arrange it in the fitted preprocessor's order."""
        if not self.is_ready:
            raise PredictionServiceNotReadyError(
                "Prediction artifacts have not been initialized"
            )
        if not isinstance(student_data, Mapping):
            raise PredictionInputError("Prediction input must be a mapping")

        supplied_features = set(student_data)
        expected_features = set(self.input_features)
        missing = sorted(expected_features - supplied_features)
        unexpected = sorted(supplied_features - expected_features)
        if missing or unexpected:
            self.logger.error(
                "Prediction input validation failed",
                missing=missing,
                unexpected=unexpected,
            )
            details = []
            if missing:
                details.append(f"missing fields: {missing}")
            if unexpected:
                details.append(f"unexpected fields: {unexpected}")
            raise PredictionInputError("; ".join(details))

        row = {name: student_data[name] for name in self.input_features}
        frame = pd.DataFrame([row], columns=self.input_features)

        for column, (minimum, maximum) in self.config.numeric_bounds.items():
            value = row[column]
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(
                value, (int, float, np.number)
            ):
                raise PredictionInputError(f"{column} must be a number or null")

            if self.config.use_numeric_bounds and (
                not np.isfinite(value) or not minimum <= value <= maximum
            ):
                self.logger.error(
                    "Column value is not within bounds",
                    column=column,
                    value=value,
                    minimum=minimum,
                    maximum=maximum,
                )
                raise PredictionInputError(
                    f"{column} must be between {minimum:g} and {maximum:g}"
                )

        self._validate_categories(row)

        for indicator in self.indicator_features:
            source_column = indicator.removesuffix("_missing")
            if source_column not in frame.columns:
                raise PredictionInputError(
                    f"Cannot construct fitted indicator feature '{indicator}'"
                )
            frame[indicator] = frame[source_column].isna().astype(int)

        return frame.loc[:, self.preprocessor.feature_names_in_]

    def _validate_categories(self, row: Mapping[str, Any]) -> None:
        """Reject category values outside the fitted encoders' known categories."""
        for _, transformer, columns in self.preprocessor.transformers_:
            named_steps = getattr(transformer, "named_steps", {})
            encoder = named_steps.get("encoder") if named_steps else None
            categories = getattr(encoder, "categories_", ())
            for column, allowed_values in zip(columns, categories, strict=False):
                value = row.get(column)
                if value is None:
                    continue
                if not isinstance(value, str) or value not in allowed_values:
                    self.logger.error(
                        "Category value is not allowed",
                        column=column,
                        value=value,
                        allowed_values=list(allowed_values),
                    )
                    raise PredictionInputError(
                        f"{column} must be one of the configured categories"
                    )

    def preprocess_prediction_data(self, student_frame: pd.DataFrame) -> np.ndarray:
        """Transform one validated record without fitting any preprocessing."""
        if not self.is_ready:
            self.logger.critical(
                "Prediction artifacts are not ready for preprocessing",
                func="preprocess_prediction_data",
            )
            raise PredictionServiceNotReadyError(
                "Prediction artifacts have not been initialized"
            )
        transformed = self.preprocessor.transform(student_frame)
        if not isinstance(transformed, np.ndarray):
            raise RuntimeError("Preprocessor did not return a dense feature array")
        if transformed.ndim != 2 or transformed.shape[0] != 1:
            raise RuntimeError("Preprocessor did not return one transformed record")
        if transformed.shape[1] != self.model.n_features_in_:
            raise RuntimeError(
                "Transformed input feature count does not match the trained model"
            )
        return transformed

    def predict_student_performance(
        self, student_data: Mapping[str, Any], request_id: str
    ) -> PredictionResult:
        """Return a traceable, validated prediction for one student."""
        if self.model is None or self.model_name is None or self.model_version is None:
            self.logger.critical(
                "Prediction artifacts are not ready for prediction",
                func="predict_student_performance",
            )
            raise PredictionServiceNotReadyError(
                "Prediction artifacts have not been initialized"
            )

        model_name = self.model_name
        model_version = self.model_version
        prediction_id = str(request_id)
        started_at = time.perf_counter()
        self.logger.info("Prediction request received", prediction_id=prediction_id)

        try:
            validated_input = self.validate_prediction_input(student_data)
            transformed_input = self.preprocess_prediction_data(validated_input)
            predictions = np.asarray(self.model.predict(transformed_input))
            if predictions.size != 1 or not np.issubdtype(predictions.dtype, np.number):
                raise RuntimeError("Model did not return one numeric prediction")

            predicted_grade = float(predictions.reshape(-1)[0])

            elapsed_ms = (time.perf_counter() - started_at) * 1000
            result: PredictionResult = {
                "prediction_id": prediction_id,
                "status": "success",
                "predicted_grade": predicted_grade,
                "model": {
                    "name": model_name,
                    "version": model_version,
                },
            }
            self.logger.info(
                "Prediction completed",
                result=result,
                duration_ms=round(elapsed_ms, 2),
            )
            return result
        except Exception as exc:
            failure_result: PredictionResult = {
                "prediction_id": prediction_id,
                "status": "failed",
                "predicted_grade": float("nan"),
                "model": {
                    "name": model_name,
                    "version": model_version,
                },
            }
            self.logger.critical(
                "Prediction failed",
                result=failure_result,
                duration_ms=round((time.perf_counter() - started_at) * 1000, 2),
                error=str(exc),
                exc_info=True,
            )
            raise


__all__ = [
    "PredictConfig",
    "PredictionInputError",
    "PredictionPipeline",
    "PredictionResult",
    "PredictionServiceNotReadyError",
]

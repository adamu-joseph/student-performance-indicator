"""FastAPI application exposing student grade predictions."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from student_perform.pipeline import (
    PredictConfig,
    PredictionInputError,
    PredictionPipeline,
    PredictionResult,
    PredictionServiceNotReadyError,
)
from student_perform.utils.logger import get_logger
from student_perform.utils.utils import (
    DATA_VALIDATION_CONFIG,
    MODEL_ARTIFACTS_PATH,
    MODEL_PREDICTION_CONFIG,
)

logger = get_logger()
config = PredictConfig.from_yaml(
    logger,
    prediction_config_path=MODEL_PREDICTION_CONFIG,
    validation_config_path=DATA_VALIDATION_CONFIG,
)
numeric_bounds = config.numeric_bounds
strict = config.use_numeric_bounds


class PredictionRequest(BaseModel):
    """Validated single-student feature record."""

    model_config = ConfigDict(extra="forbid")

    Hours_Studied: Annotated[
        float | None,
        Field(
            ge=int(numeric_bounds["Hours_Studied"][0]),
            le=int(numeric_bounds["Hours_Studied"][1]),
            strict=strict,
        ),
    ]
    Attendance: Annotated[
        float | None,
        Field(
            ge=int(numeric_bounds["Attendance"][0]),
            le=int(numeric_bounds["Attendance"][1]),
            strict=strict,
        ),
    ]
    Sleep_Hours: Annotated[
        float | None,
        Field(
            ge=int(numeric_bounds["Sleep_Hours"][0]),
            le=int(numeric_bounds["Sleep_Hours"][1]),
            strict=strict,
        ),
    ]
    Previous_Scores: Annotated[
        float | None,
        Field(
            ge=int(numeric_bounds["Previous_Scores"][0]),
            le=int(numeric_bounds["Previous_Scores"][1]),
            strict=strict,
        ),
    ]
    Tutoring_Sessions: Annotated[
        float | None,
        Field(
            ge=int(numeric_bounds["Tutoring_Sessions"][0]),
            le=int(numeric_bounds["Tutoring_Sessions"][1]),
            strict=strict,
        ),
    ]
    Physical_Activity: Annotated[
        float | None,
        Field(
            ge=int(numeric_bounds["Physical_Activity"][0]),
            le=int(numeric_bounds["Physical_Activity"][1]),
            strict=strict,
        ),
    ]
    Parental_Involvement: Literal["Low", "Medium", "High"] | None
    Access_to_Resources: Literal["Low", "Medium", "High"] | None
    Extracurricular_Activities: Literal["No", "Yes"] | None
    Motivation_Level: Literal["Low", "Medium", "High"] | None
    Internet_Access: Literal["No", "Yes"] | None
    Family_Income: Literal["Low", "Medium", "High"] | None
    Teacher_Quality: Literal["Low", "Medium", "High"] | None
    School_Type: Literal["Public", "Private"] | None
    Peer_Influence: Literal["Negative", "Neutral", "Positive"] | None
    Learning_Disabilities: Literal["No", "Yes"] | None
    Parental_Education_Level: Literal["High School", "College", "Postgraduate"] | None
    Distance_from_Home: Literal["Far", "Moderate", "Near"] | None
    Gender: Literal["Female", "Male"] | None


class ModelMetadata(BaseModel):
    """Identity of the loaded model artifact."""

    model_config = ConfigDict(extra="forbid")

    name: str
    version: str


class PredictionResponse(BaseModel):
    """Successful prediction response."""

    model_config = ConfigDict(extra="forbid")

    prediction_id: str
    status: Literal["success", "failed"]
    predicted_grade: float
    model: ModelMetadata


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Load model artifacts once before serving prediction requests."""
    prediction_pipeline = PredictionPipeline(
        logger=logger, config=config, artifact_dir=MODEL_ARTIFACTS_PATH
    )
    prediction_pipeline.initialize_artifacts()
    application.state.prediction_pipeline = prediction_pipeline
    yield


app = FastAPI(
    title="Student Performance Prediction API",
    description="Predict an end-of-semester grade for one student.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://superdb.pages.dev",
        "http://localhost:3000",  # local development
    ],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_request_id(request: Request, call_next):
    request_id = str(uuid4())
    request.state.request_id = request_id
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    return response


@app.exception_handler(RequestValidationError)
async def handle_request_validation_error(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    errors = [
        {"location": error["loc"], "message": error["msg"], "type": error["type"]}
        for error in exc.errors()
    ]
    logger.warning(
        "Prediction request rejected by API validation",
        request_id=getattr(request.state, "request_id", None),
        errors=errors,
    )
    return JSONResponse(
        status_code=422,
        content={
            "detail": "Invalid prediction request",
            "errors": errors,
            "request_id": getattr(request.state, "request_id", None),
        },
    )


@app.exception_handler(PredictionInputError)
async def handle_prediction_input_error(
    request: Request, exc: PredictionInputError
) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content={
            "detail": str(exc),
            "request_id": getattr(request.state, "request_id", None),
        },
    )


@app.exception_handler(PredictionServiceNotReadyError)
async def handle_prediction_service_not_ready(
    request: Request, exc: PredictionServiceNotReadyError
) -> JSONResponse:
    logger.error(
        "Prediction service is not ready",
        request_id=getattr(request.state, "request_id", None),
        error=str(exc),
    )
    return JSONResponse(
        status_code=503,
        content={
            "detail": "Prediction service is unavailable",
            "request_id": getattr(request.state, "request_id", None),
        },
    )


@app.exception_handler(Exception)
async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
    logger.error(
        "Unexpected prediction API error",
        request_id=getattr(request.state, "request_id", None),
        error=str(exc),
        exc_info=True,
    )
    return JSONResponse(
        status_code=500,
        content={
            "detail": "An internal prediction error occurred",
            "request_id": getattr(request.state, "request_id", None),
        },
    )


@app.get("/health")
def health(request: Request) -> dict[str, str]:
    """Report readiness only after compatible artifacts have loaded."""
    prediction_pipeline: PredictionPipeline | None = getattr(
        request.app.state, "prediction_pipeline", None
    )
    if prediction_pipeline is None or not prediction_pipeline.is_ready:
        raise PredictionServiceNotReadyError(
            "Prediction artifacts have not been initialized"
        )
    return {"status": "ready"}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: Request, student: PredictionRequest) -> PredictionResult:
    """Predict an end-of-semester grade for one student."""
    prediction_pipeline: PredictionPipeline | None = getattr(
        request.app.state, "prediction_pipeline", None
    )
    if prediction_pipeline is None:
        raise PredictionServiceNotReadyError(
            "Prediction artifacts have not been initialized"
        )
    return prediction_pipeline.predict_student_performance(
        student.model_dump(), request_id=request.state.request_id
    )


if tuple(PredictionRequest.model_fields) != config.expected_features:
    raise RuntimeError("API request schema does not match the prediction pipeline")


__all__ = ["app", "PredictionRequest", "PredictionResponse"]

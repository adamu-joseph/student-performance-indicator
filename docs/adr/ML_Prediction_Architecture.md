# ML Prediction Architecture

Status: Accepted

## Context

The Student Performance Prediction requires a reliable prediction pipeline to process new student data and generate end-of-semester grade predictions using a trained machine learning model. The prediction service will be exposed as a RESTful API using FastAPI.

The architecture must use object oriented programming, configuration and event driven architecture, reuse the project's existing model artifacts and centralized logger.

## Decision

Implement a single-record prediction workflow using OOP coordinated by a event driven architecture and exposed through a FastAPI REST API.

Load the existing model artifacts once when the application starts. Validate incoming data, apply the fitted preprocessor, generate a prediction, and return a structured response.

## Architecture

### 1. Model and Preprocessor Initialization at application_startup (`initialize_artifacts`)

**Purpose**: Load and prepare the model artifacts before the API accepts prediction requests

**Responsibilities**:

- Retrieve the approved trained model from artifacts folder.
- Retrieve the preprocessor associated with the selected model
- Ensure the model and preprocessor are compatible and version-linked
- Load both artifacts once during FastAPI application startup
- Reuse the loaded artifacts for subsequent prediction requests
- Prevent the service from becoming ready when required artifacts are missing or incompatible
- Do not retrain the model during application startup or prediction requests

**Output**: Loaded model and corresponding preprocessor available to the prediction service

### 2. API Request Validation (`prediction_request_validation`)

**Purpose**: Validate incoming student data at the API boundary

**Responsibilities**:

- Define the request schema using Pydantic
- Validate required fields and data types
- Validate allowed values and basic field constraints
- Reject malformed requests before they reach the prediction pipeline
- Return appropriate FastAPI validation responses

**Input**: Single-student prediction request  
**Output**: Validated request data

### 3. Input Preparation and Pipeline Validation (`validate_prediction_input`)

**Purpose**: Convert the validated request into the expected ML input structure and enforce model-specific input requirements

**Responsibilities**:

- Convert request data into the expected tabular structure
- Check for missing or invalid values
- Ensure feature ordering is correct where required
- Raise descriptive errors when input does not meet ML pipeline requirements

**Input**: Validated request data  
**Output**: Validated prediction input in the expected data structure

### 4. Data Preprocessing (`preprocess_prediction_data`)

**Purpose**: Apply the fitted preprocessing transformations to incoming student data

**Responsibilities**:

- Use the preprocessor loaded during application startup
- Apply transformations using `transform()`
- Preserve the preprocessing behavior used during model training
- Do not call `fit()` or `fit_transform()` on prediction data
- Ensure transformed features are compatible with the trained model

**Input**: Validated prediction input, loaded preprocessor  
**Output**: Transformed prediction features

### 5. Prediction (`predict_student_performance`)

**Purpose**: Generate a prediction using the loaded trained model

**Responsibilities**:

- Pass transformed features to the loaded model
- Generate a prediction using the model's `predict()` method
- Validate the prediction output's shape and type
- Check domain-specific plausibility of the predicted grade
- Avoid silently changing invalid predictions to make them appear valid
- Capture relevant prediction execution information using the existing logger

**Input**: Transformed prediction features, loaded model  
**Output**: Validated predicted grade

### 6. Response Construction (`build_prediction_response`)

**Purpose**: Format the prediction result into the agreed API response structure

**Responsibilities**:

- Generate or assign a unique prediction ID
- Include the prediction status
- Include the predicted grade
- Include model metadata:
  - Model name
  - Model version
- Return a consistent response structure
- Keep improvement recommendations outside this response unless a separate recommendation mechanism is designed

**Input**: Predicted grade, prediction ID, model metadata  
**Output**: Structured prediction response

### 7. Error Handling and Logging

**Purpose**: Handle prediction failures consistently and record relevant events using the existing centralized logger

**Responsibilities**:

- Reuse the project's existing centralized logger
- Log model and preprocessor initialization
- Log prediction requests and completion
- Log validation failures and prediction errors
- Log prediction execution duration
- Include request and prediction identifiers where available
- Avoid logging sensitive student information
- Use appropriate HTTP status codes.
  Examples
  - `422`: Invalid request or validation failure
  - `503`: Prediction service or required model artifacts unavailable
  - `500`: Unexpected internal processing failure
- Use consistent error responses
- Avoid exposing internal stack traces or sensitive implementation details to API clients

**Input**: Initialization events, prediction events, and exceptions  
**Output**: Logged events and appropriate API error responses

## Implemented API Contract

- `GET /health` reports readiness after both compatible artifacts load.
- `POST /predict` accepts one JSON object with the 19 feature fields defined by
  `config/data_validation_config.yaml` and the category mappings in
  `config/feature_engineering_config.yaml`. All fields are required; nullable
  values are accepted where fitted imputers can handle them.
- Numeric request fields are checked against the configured observed ranges.
  Predictions must be finite and within the current grade domain of 0–101;
  invalid model output is reported as an error rather than clipped.
- Successful responses contain `prediction_id`, `status`, `predicted_grade`,
  and `model` metadata (`name` and a 12-character SHA-256 identifier derived
  from the model/preprocessor artifact pair).
- Clients can send requests to `http://localhost:8000/predict`; OpenAPI docs
  are available at `/docs`.

## Data Flow

```text
FastAPI Startup → Load Model and Preprocessor → Verify Artifact Compatibility
                                                       ↓
                                                Service Ready
                                                       ↓
Single-Student Request → Pydantic Validation → Prepare Input Data
                                                       ↓
                                            Pipeline-Level Validation
                                                       ↓
                                            Preprocessor Transform data
                                                       ↓
                                              Trained Model predicts
                                                       ↓
                                             Validate Prediction
                                                       ↓
                                             Build API Response
                                                       ↓
                                  Prediction + Status + Prediction ID
                                           + Model Metadata
```

## Constraints

### Current Limitations

1. **Prediction mode**: Supports single-student prediction only; batch prediction is outside the initial scope
2. **Artifact loading**: Model and preprocessor are loaded once at application startup
3. **Artifact compatibility**: The model must be used with its corresponding preprocessor
4. **Preprocessing**: Prediction data must only be transformed; preprocessing must not be fitted again during inference
5. **Recommendations**: Improvement recommendations are not included in the prediction response
6. **Monitoring**: The monitoring scope has not yet been decided
7. **API schema evolution**: Input fields and value constraints follow the current
   validation and feature-engineering configuration; changing them requires keeping
   the API request schema and trained artifacts compatible.

## Consequences

### Positive

- **Consistency**: Reusing the fitted preprocessor preserves training-time transformations
- **Efficiency**: Loading artifacts once at startup avoids repeated model-loading overhead
- **Traceability**: Prediction IDs and model metadata make predictions identifiable
- **Validation**: API-level and pipeline-level validation protect different parts of the workflow
- **Maintainability**: Reusing the existing logger and avoiding duplicate infrastructure keeps the implementation consistent with the project
- **API integration**: FastAPI provides a clear REST interface for prediction requests

### Negative

- **Startup dependency**: The service cannot become ready if required model artifacts cannot be loaded or verified
- **Single-record limitation**: Multiple students require separate requests until batch prediction is implemented
- **Artifact update process**: A newly approved model may require application restart or a separately designed model-refresh mechanism
- **Operational decisions outstanding**: Monitoring, deployment, security, and detailed testing requirements still need to be defined

## Related Documents

- `src/steps/` - Prediction pipeline step implementations
- `src/pipeline/` - Prediction pipeline orchestration
- `artifacts/models` - Existing model and preprocessing artifact retrieval components
- `src/utils/` - Existing centralized logging implementation
- `App.py` - FastAPI routes, request schemas, startup lifecycle, and exception handling

**Last Updated:** 11th-12-2026  
**Maintainer:** Joseph Ohigwere Adamu

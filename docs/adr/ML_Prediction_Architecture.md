# ML Prediction Architecture

Status: Accepted

## Context

The Student Performance Prediction requires a reliable prediction pipeline to process new student data and generate end-of-semester grade predictions using a trained machine learning model. The prediction service will be exposed as a RESTful API using FastAPI.

The architecture must use modular functions and pipeline orchestration, reuse the project's existing model artifacts and centralized logger, and avoid unnecessary abstractions or configuration layers.

## Decision

Implement a single-record prediction workflow using modular functions coordinated by a prediction pipeline and exposed through a FastAPI REST API.

Load the approved trained model and its corresponding preprocessor once when the application starts. Validate incoming data at both the API and pipeline levels, apply the fitted preprocessing transformations, generate a prediction, and return a structured response.

Do not use object-oriented programming for the prediction workflow or YAML configuration.

## Architecture

### 1. Model and Preprocessor Initialization (`application_startup`)

**Purpose**: Load and prepare the model artifacts before the API accepts prediction requests

**Responsibilities**:

- Retrieve the approved trained model from the MLflow Model Registry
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
- Validate required feature names and columns
- Check feature data types and expected structure
- Check for missing or invalid values
- Enforce feature consistency with the data used during model training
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

### 7. Prediction Pipeline (`prediction_pipeline`)

**Purpose**: Coordinate the modular prediction functions in the correct order

**Responsibilities**:

- Receive validated single-student input from the API layer
- Execute pipeline-level input validation
- Execute preprocessing
- Generate the prediction
- Validate and format the prediction output
- Construct the structured response
- Propagate failures to the API layer for appropriate error handling

**Input**: Validated single-student request data  
**Output**: Structured prediction result

### 8. Error Handling and Logging

**Purpose**: Handle prediction failures consistently and record relevant events using the existing centralized logger

**Responsibilities**:

- Reuse the project's existing centralized logger
- Log model and preprocessor initialization
- Log prediction requests and completion
- Log validation failures and prediction errors
- Log prediction execution duration
- Include request and prediction identifiers where available
- Avoid logging sensitive student information unnecessarily
- Use appropriate HTTP status codes:
  - `422`: Invalid request or validation failure
  - `503`: Prediction service or required model artifacts unavailable
  - `500`: Unexpected internal processing failure
- Use consistent error responses
- Avoid exposing internal stack traces or sensitive implementation details to API clients

**Input**: Initialization events, prediction events, and exceptions  
**Output**: Logged events and appropriate API error responses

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
                                              Preprocessor Transform
                                                       ↓
                                                Trained Model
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
2. **Programming style**: Uses modular functions and pipeline orchestration; no object-oriented prediction workflow
3. **Configuration**: YAML configuration is not used
4. **Artifact loading**: Model and preprocessor are loaded once at application startup
5. **Artifact compatibility**: The model must be used with its corresponding preprocessor
6. **Preprocessing**: Prediction data must only be transformed; preprocessing must not be fitted again during inference
7. **Recommendations**: Improvement recommendations are not included in the prediction response
8. **Monitoring**: The monitoring scope has not yet been decided
9. **API contract**: Exact endpoint path and complete request schema remain to be specified

## Consequences

### Positive

- **Modularity**: Independent functions provide clear separation of responsibilities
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

## Future Considerations

1. Define the complete Pydantic request and response schemas, including field constraints
2. Define the API endpoint path and API versioning strategy
3. Decide on operational monitoring and ML monitoring, including data drift and model performance tracking
4. Define unit, integration, API contract, and end-to-end testing requirements
5. Define deployment, security, authentication, and rate-limiting requirements
6. Define health and readiness endpoints, including behavior when model artifacts are unavailable
7. Define how newly approved model versions are deployed and loaded by the running service
8. Consider batch prediction as a future capability if required
9. Consider a separate recommendation mechanism if improvement recommendations are to be returned to users

## Related Documents

- `src/steps/` - Prediction pipeline step implementations
- `src/pipeline/` - Prediction pipeline orchestration
- `src/` - Existing model and preprocessing artifact retrieval components
- `src/` - Existing centralized logging implementation
- FastAPI application module - API routes, request schemas, startup lifecycle, and exception handling

**Last Updated:** 25th-11-2026  
**Maintainer:** Joseph Ohigwere Adamu

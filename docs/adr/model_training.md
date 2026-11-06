# Model Training Architecture

Status: Implemented

## Context
The student performance prediction system requires a robust model training pipeline to train multiple regression models, evaluate their performance, and select the best performer based on configured criteria. The training process must handle model initialization, fitting, prediction, metric calculation, cross-validation, and model selection while maintaining reproducibility and traceability.

The model training pipeline must integrate seamlessly with ZenML's artifact management system, following the project's established architecture: **configuration → component → step → pipeline**.

## Decision
Implement a modular, focused model training process using ZenML pipeline orchestration. Each layer has a single, well-defined responsibility, and artifacts (arrays, models, metrics) flow automatically through ZenML's artifact store without manual file I/O.

## Architecture

### Layer 1: Configuration (`config/model_training_config.yaml`)

**Purpose**: Define model hyperparameters, evaluation metrics, and selection criteria

**Responsibilities**:
- Define experiment settings (name, random seed, CV folds, parallelism)
- Specify default model hyperparameters for each algorithm
- **Define hyperparameter search spaces for RandomizedSearchCV**
- Configure RandomizedSearchCV settings (n_iter, verbose, use_random_search)
- Configure evaluation metrics to track
- Set model selection criterion and direction (higher/lower is better)
- Define minimum improvement threshold for model comparison

### Layer 2: Component (`components/model_trainer.py`)

**Purpose**: Encapsulate model training, evaluation, and selection logic in reusable, testable classes

**Classes**:

#### `ModelTrainingConfig` (Frozen Dataclass)
- Immutable configuration loaded from YAML
- Validates config file structure on load
- Provides type-safe access to training parameters
- **Fields**:
  - `experiment_name`, `random_state`, `cv_folds`, `n_jobs`
  - `use_random_search`, `n_iter`, `verbose` (RandomizedSearchCV settings)
  - `active_models` (tuple of model keys to train)
  - `models_settings` (dict of model name → default hyperparameters)
  - `search_spaces` (dict of model name → hyperparameter distributions)
  - `metrics` (dict with primary metric and tracked metrics)
  - `selection_criterion`, `higher_is_better`, `min_improvement`

#### `ModelTrainer` (Trainer Class)
- **`__init__(config: ModelTrainingConfig)`**: Initialize with validated config, stores `best_params` dict
- **Public methods** (orchestration):
  - **`initialize_models() -> dict[str, Any]`**: Initialize all configured models (24 lines)
  - **`evaluate_model(model_name, model, model_key, x_train, y_train, x_test, y_test) -> tuple[model, dict]`**: Orchestrate evaluation with optional hyperparameter tuning (95 lines)
  - **`train_all_models(x_train, y_train, x_test, y_test) -> dict[str, dict[str, float]]`**: Train all models with tuning, collect metrics (55 lines)
  - **`select_best_model() -> tuple[str, Any, dict[str, float]]`**: Select best based on criterion (47 lines)

- **6 Private methods** (single-responsibility):
  - **`_get_param_distribution(model_key) -> dict | None`**: Get hyperparameter search space for model (5 lines)
  - **`_fit_model(model, x_train, y_train) -> model`**: Fit model on training data (13 lines)
  - **`_predict(model, x) -> np.ndarray`**: Generate predictions (11 lines)
  - **`_calculate_metrics(y_true, y_pred, prefix) -> dict`**: Calculate regression metrics (18 lines)
  - **`_cross_validate(model, x_train, y_train) -> dict`**: Perform k-fold cross-validation with proper metric mapping (35 lines)
  - **`_evaluate_predictions(y_train, y_train_pred, y_test, y_test_pred) -> dict`**: Orchestrate metric calculation (18 lines)

**Design Principles**:
- Each method has single, clear responsibility
- Methods are focused (11-47 lines each)
- No side effects (no file I/O, models returned, not saved)
- Returns metrics and models - caller decides action
- Private methods build results, public methods orchestrate

**Evaluation Pipeline Structure**:
```python
evaluate_model() [orchestrator]
  ├─ _fit_model()              # Fit on training data
  ├─ _predict()                # Generate train predictions
  ├─ _predict()                # Generate test predictions
  ├─ _evaluate_predictions()   # Orchestrate metrics
  │   ├─ _calculate_metrics()  # Train metrics (R², MAE, MSE, RMSE)
  │   └─ _calculate_metrics()  # Test metrics (R², MAE, MSE, RMSE)
  └─ _cross_validate()         # 5-fold CV on training data
```

**Training Results Structure**:
```python
{
    "LinearRegression": {
        "train_r2": 0.85,
        "train_mae": 5.2,
        "train_mse": 45.3,
        "train_rmse": 6.7,
        "test_r2": 0.82,
        "test_mae": 5.8,
        "test_mse": 52.1,
        "test_rmse": 7.2,
        "cv_r2_mean": 0.81,
        "cv_r2_std": 0.03,
    },
    "KNNRegression": {...},
}
```

### Layer 3: Steps (`steps/model_training_step.py`)

**Purpose**: Wrap component logic in ZenML steps for pipeline orchestration

**Steps**:

#### `model_training_config_step(config_path?) -> ModelTrainingConfig`
- Loads model training configuration from YAML
- Returns validated config as ZenML artifact
- Handles file not found and parsing errors
- Uses default config path if not provided

#### `model_training_step(x_train, x_test, y_train, y_test, config) -> tuple[3 artifacts]`
- Takes array artifacts directly from feature engineering step
- Initializes `ModelTrainer(config)` component
- Orchestrates full training pipeline:
  1. Initialize all configured models (LinearRegression, KNNRegression)
  2. Train each model with k-fold cross-validation
  3. Evaluate models using MAE, MSE, RMSE, and R² metrics
  4. Select the best model based on configured criterion
  5. Log summary of all models with metrics
- Returns 3 artifacts:
  - `best_model` (fitted sklearn model instance)
  - `best_model_name` (str)
  - `training_results` (dict[str, dict[str, float]])
- **No file loading** - receives arrays as artifacts
- **No file saving** - returns model and metrics, ZenML handles storage

#### `save_training_report_step(training_results, best_model_name, output_dir?) -> Path`
- **Optional step** for human readability
- Saves training results as formatted JSON
- Includes best model name and all model metrics
- Returns path to JSON file
- The results dict is already stored by ZenML as artifact
- This provides a convenient JSON export for inspection
- Default output: `artifacts/reports/training/training_report.json`

**Key Design Decisions**:
- Steps receive and return **actual artifacts** (arrays, models, dicts), not paths
- ZenML automatically serializes and stores all artifacts
- Fitted models are ready for immediate use in evaluation/deployment
- Steps focus on orchestration, not I/O

### Layer 4: Pipeline (`pipeline/train_pipeline.py`)

**Purpose**: Orchestrate model training steps in the training pipeline

**Integration**:
```python
# Step 7.1: Load model training configuration
logger.info("Pipeline Step 7.1: Loading Model Training Configuration")
if model_training_config:
    training_config = model_training_config_step(
        config_path=model_training_config
    )
else:
    training_config = model_training_config_step()  # Default config

# Step 7.2: Train models and select best
logger.info("Pipeline Step 7.2: Training Models and Selecting Best")
best_model, best_model_name, training_results = model_training_step(
    x_train=x_train,     # Array artifact from feature engineering
    x_test=x_test,       # Array artifact from feature engineering
    y_train=y_train,     # Array artifact from feature engineering
    y_test=y_test,       # Array artifact from feature engineering
    config=training_config,  # Config artifact from step 7.1
)

# Step 7.3: Save training report (optional JSON export)
logger.info("Pipeline Step 7.3: Saving Training Report to JSON")
training_report_path = save_training_report_step(
    training_results=training_results,
    best_model_name=best_model_name,
)
```

**Artifact Flow**:
```
Feature Engineering Step (feature_engineering_step)
      ↓
  (x_train, x_test, y_train, y_test, preprocessor) as np.ndarray artifacts
      ↓
Model Training Config Step → training_config (ModelTrainingConfig artifact)
      ↓
Model Training Step → 3 artifacts:
  - best_model (fitted sklearn model)
  - best_model_name (str)
  - training_results (dict[str, dict[str, float]])
      ↓
Save Training Report Step → training_report_path (Path artifact)
      ↓
Model Evaluation Step (next to refactor)
```

## Refactoring Changes

### Configuration Layer Changes
**Before**:
- Had unused `output_dir: artifacts/models` field for file storage

**After**:
- Removed `output_dir` - ZenML handles artifact storage automatically
- Config focused purely on training parameters and selection criteria

### Component Layer Changes
**Before**:
- `evaluate_model()` was a 33-line method doing too much:
  - Fit model
  - Generate train predictions
  - Generate test predictions
  - Calculate train metrics
  - Calculate test metrics
  - Run cross-validation
  - Combine metrics
- Prediction generation was inlined in `evaluate_model()`
- Metric calculation for train/test was repeated code

**After**:
- **Added `_predict()` method** (11 lines):
  - Single responsibility: generate predictions using fitted model
  - Extracted from inline code in `evaluate_model()`
  - Reusable for both train and test predictions

- **Added `_evaluate_predictions()` method** (18 lines):
  - Single responsibility: orchestrate metric calculation for train/test
  - Calls `_calculate_metrics()` twice
  - Combines results into single dict
  - Reduces duplication in `evaluate_model()`

- **Refactored `evaluate_model()`** (29 lines):
  - Now a clear orchestrator with 5 steps
  - Delegates to focused private methods
  - Much more readable and testable
  - Each step has one line with clear purpose

**Method Size Breakdown** (Before → After):
- `evaluate_model`: 33 lines → 29 lines (more readable, delegates work)
- New `_predict`: 0 → 11 lines (extracted responsibility)
- New `_evaluate_predictions`: 0 → 18 lines (extracted responsibility)
- **Total lines similar, but responsibilities now separated**

### Step Layer Changes
**Before**:
- Only `model_training_config_step` and `model_training_step`
- No JSON report export for human inspection
- Training results only available as ZenML artifact

**After**:
- **Added `save_training_report_step()`**:
  - Optional JSON export of training results
  - Follows same pattern as `save_validation_report_step()`
  - Creates `artifacts/reports/training/training_report.json`
  - Includes best model name and all model metrics
  - Human-readable format for external inspection

- **Added imports**:
  - `import json` for serialization
  - `DEFAULT_OUTPUT_DIR` for report location

- **Updated `__all__`**:
  - Exported `save_training_report_step`

### Pipeline Layer Changes
**Before**:
```python
# Step 7.1: Load config
training_config = model_training_config_step(...)

# Step 7.2: Train models
best_model, best_model_name, training_results = model_training_step(...)

# No report saving step
```

**After**:
```python
# Step 7.1: Load config
training_config = model_training_config_step(...)

# Step 7.2: Train models
best_model, best_model_name, training_results = model_training_step(...)

# Step 7.3: Save training report (new)
training_report_path = save_training_report_step(
    training_results=training_results,
    best_model_name=best_model_name,
)
```

## Training Process

### 1. Model Initialization
- **Supported Models**: LinearRegression, KNNRegression
- **Initialization**: Models instantiated with hyperparameters from config
- **Storage**: Models stored in `self.models` dictionary
- **Logging**: Each model initialization logged with parameters

### 2. Model Training
- **Method**: `train_all_models(x_train, y_train, x_test, y_test)`
- **Process**:
  1. Iterate through all initialized models
  2. Call `evaluate_model()` for each
  3. Collect metrics in results dictionary
  4. Handle training failures gracefully (store error in results)
  5. Log each model's performance
- **Output**: Dictionary mapping model names to metrics

### 3. Model Evaluation (per model)
- **Method**: `evaluate_model(model_name, model, model_key, x_train, y_train, x_test, y_test)`
- **Pipeline**:
  1. **Hyperparameter Tuning** (if enabled):
     - Check if `use_random_search=True` in config
     - Get hyperparameter search space for model
     - Run RandomizedSearchCV with configured n_iter and cv_folds
     - Use best estimator from search
     - Store best parameters in `self.best_params`
  2. **Fit**: Train model on training data (or use best model from search)
  3. **Predict Train**: Generate predictions on training set
  4. **Predict Test**: Generate predictions on test set
  5. **Calculate Train Metrics**: R², MAE, MSE, RMSE
  6. **Calculate Test Metrics**: R², MAE, MSE, RMSE
  7. **Cross-Validate**: 5-fold CV on final model
  8. **Combine**: Merge train, test, and CV metrics
  9. **Return**: Tuple of (fitted_model, metrics_dict)

### 4. Metrics Calculation
- **R² Score**: Coefficient of determination (goodness of fit)
- **MAE**: Mean Absolute Error (average absolute difference)
- **MSE**: Mean Squared Error (average squared difference)
- **RMSE**: Root Mean Squared Error (square root of MSE)
- **CV R² Mean**: Average R² across CV folds
- **CV R² Std**: Standard deviation of R² across CV folds

### 5. Hyperparameter Tuning with RandomizedSearchCV
- **Enabled**: Controlled by `use_random_search` flag in config (default: true)
- **Method**: RandomizedSearchCV for efficient hyperparameter search
- **Iterations**: Configurable via `n_iter` (default: 20 random combinations)
- **Search Spaces**: Defined per model in `config.models.search_spaces`
- **Scoring**: Uses primary metric from config (r2_score, mae, mse, rmse)
- **Cross-Validation**: Uses configured `cv_folds` during search
- **Parallelism**: Uses all CPU cores (`n_jobs=-1`)
- **Reproducibility**: Fixed `random_state` ensures deterministic search
- **Output**: Best estimator and best parameters stored
- **Logging**: Logs best parameters and best score for each model
- **Fallback**: If no search space defined, uses default parameters

**Supported Search Spaces**:
```yaml
search_spaces:
  linear_regression:
    fit_intercept: [true, false]
    positive: [true, false]
  
  knn_regression:
    n_neighbors: [3, 5, 7, 9, 11, 15, 20]
    weights: [uniform, distance]
    algorithm: [auto, ball_tree, kd_tree, brute]
    leaf_size: [10, 20, 30, 40, 50]
    p: [1, 2]  # 1=manhattan, 2=euclidean
```

**Search Process**:
1. Sample `n_iter` random combinations from search space
2. For each combination:
   - Train model with those hyperparameters
   - Evaluate with k-fold cross-validation
   - Record mean CV score
3. Select combination with best CV score
4. Refit model on full training set with best hyperparameters
5. Return best estimator for final evaluation

### 6. Cross-Validation
- **Folds**: 5-fold cross-validation (configurable)
- **Scoring**: Configurable primary metric (r2, mae, mse, rmse)
- **Metric Mapping**: Automatically maps to sklearn scoring strings (e.g., "neg_mean_absolute_error")
- **Parallelism**: Uses all CPU cores (`n_jobs=-1`)
- **Error Handling**: Returns zero mean/std on failure
- **Purpose**: Assess model stability and generalization
- **Applied Twice**: During RandomizedSearchCV and on final model

### 7. Model Selection
- **Method**: `select_best_model()`
- **Criterion**: Configurable (default: `test_r2_score`)
- **Direction**: Configurable (higher_is_better: true/false)
- **Filter**: Excludes models with "error" in results
- **Selection**: Argmax/argmin based on criterion and direction
- **Output**: Tuple of (best_model_name, best_model_instance, best_metrics)
- **Error Handling**: Raises ValueError if no valid models
- **Note**: Best model instance includes tuned hyperparameters from RandomizedSearchCV

### 8. Report Generation
- **Format**: JSON
- **Location**: `artifacts/reports/training/training_report.json`
- **Contents**:
  ```json
  {
    "best_model": "LinearRegression",
    "models": {
      "LinearRegression": {
        "train_r2": 0.85,
        "test_r2": 0.82,
        "cv_r2_mean": 0.81,
        ...
      },
      "KNNRegression": {...}
    }
  }
  ```

## Error Handling

**Configuration Errors**:
- FileNotFoundError: Config file not found
- ValueError: Invalid YAML syntax or missing required fields
- ValueError: Unknown model type in config

**Training Errors**:
- Exception: Individual model training failure (caught, logged, stored in results)
- ValueError: No models successfully trained (raised by `select_best_model()`)
- ValueError: All models failed training (raised by `select_best_model()`)

**Exception Flow**:
```
Component → Returns metrics dict or stores {"error": str(exc)} per model
     ↓
Step → Logs model failures as warnings, propagates ValueError for critical errors
     ↓
Pipeline → Catches exceptions, logs error, halts execution
```

**Graceful Degradation**:
- Individual model failures don't halt training pipeline
- Other models continue training
- Selection step validates at least one model succeeded
- Cross-validation failures return zero mean/std (model still usable)

## Consequences

### Positive
- **Modular**: Each evaluation sub-task has dedicated method (11-47 lines)
- **Artifact-native**: Full integration with ZenML's artifact management
- **No manual I/O**: ZenML handles all serialization and storage
- **Type-safe**: Frozen dataclasses provide compile-time guarantees
- **Focused components**: Single-responsibility methods
- **Traceable**: All artifacts versioned and tracked by ZenML
- **Reproducible**: Fixed random seed ensures deterministic results
- **Extensible**: Easy to add new models to config
- **Resilient**: Individual model failures don't halt pipeline
- **Cross-validated**: CV provides stability assessment
- **Configurable**: All parameters externalized to YAML
- **Human-readable**: Optional JSON report for external inspection

### Negative
- **Limited model library**: Only LinearRegression and KNNRegression (hardcoded)
- **RandomizedSearchCV compute cost**: Hyperparameter tuning adds training time (n_iter × cv_folds × model fits)
- **No early stopping**: Training continues even if models converge
- **Memory constraints**: Loads entire dataset into memory (no streaming)
- **No feature importance**: Trained models don't log feature importance
- **Fixed CV strategy**: Only k-fold CV supported (no stratified, time-based, etc.)
- **Single metric selection**: Only one criterion for model selection

## Assumptions

1. **Array artifact flow**: Feature engineering step returns `np.ndarray` artifacts, not paths
2. **Model serialization**: ZenML can serialize sklearn model objects (LinearRegression, KNNRegressor)
3. **Fitted model persistence**: Fitted models in `self.models` remain fitted after `train_all_models()` completes
4. **Selection criterion validity**: Configured criterion (`r2_score`) exists in computed metrics
5. **Random state reproducibility**: Fixed `random_state=42` ensures deterministic splits and CV folds
6. **Cross-validation scoring**: Uses R² score for CV (configured as `scoring="r2"`)
7. **Model instance reuse**: Best model instance returned is the same instance in `self.models`
8. **No data leakage**: CV performed only on training data, not test data
9. **Numeric target**: All metrics assume continuous numeric target (regression)
10. **Test set independence**: Test set not used for model selection (only test metrics reported)
11. **Pipeline execution order**: Training occurs after feature engineering completes
12. **Artifact availability**: Next step (model evaluation) can access returned artifacts

## Remaining Issues

1. **Limited model library**: Only LinearRegression and KNNRegression - hardcoded in `initialize_models()`
   - **Impact**: Cannot easily add new models (would need code changes)
   - **Workaround**: Add models to config and update `initialize_models()` method
   - **Future**: Use factory pattern or dynamic model loading from config

2. **~~No hyperparameter tuning~~**: ✅ **IMPLEMENTED** - RandomizedSearchCV integrated
   - Models now use RandomizedSearchCV for hyperparameter optimization
   - Search spaces defined in config per model
   - Configurable n_iter, cv_folds, and random_state
   - Best parameters logged and stored in `self.best_params`
   - Can be disabled via `use_random_search: false` in config

3. **No model persistence layer**: Models saved as ZenML artifacts only
   - **Impact**: Cannot manually inspect/load models outside pipeline
   - **Workaround**: Use ZenML CLI to retrieve artifacts
   - **Future**: Add MLflow Model Registry integration

4. **Training report lacks visualizations**: JSON report is text-only
   - **Impact**: No charts for metric comparison across models
   - **Workaround**: Manually plot metrics from JSON file
   - **Future**: Add matplotlib/seaborn visualizations in report step

5. **No feature importance tracking**: Trained models don't log feature importance
   - **Impact**: Cannot interpret which features drive predictions
   - **Workaround**: Manually extract feature importance post-training
   - **Future**: Extract and log feature importance for tree-based models

6. **Single selection criterion**: Only one metric used for selection
   - **Impact**: Cannot do multi-objective optimization (e.g., balance R² and MAE)
   - **Workaround**: Manually review all metrics in JSON report
   - **Future**: Support composite selection criteria (weighted metrics)

7. **No early stopping**: Training continues even if loss plateaus
   - **Impact**: Wasted compute for iterative algorithms
   - **Note**: Less relevant for LinearRegression/KNN (closed-form/non-iterative)
   - **Future**: Add early stopping for iterative models (gradient boosting, neural nets)

8. **Cross-validation failures**: Silently return zero mean/std on CV failure
   - **Impact**: May not detect CV issues until reviewing logs
   - **Workaround**: Check logs for CV failure warnings
   - **Future**: Raise warnings or optionally fail pipeline on CV failure

## Future Enhancements

1. Add support for more models (Random Forest, Gradient Boosting, XGBoost, LightGBM)
2. ~~Implement hyperparameter tuning with GridSearchCV or RandomizedSearchCV~~ ✅ **IMPLEMENTED**
3. Add GridSearchCV as alternative to RandomizedSearchCV for exhaustive search
4. Add MLflow Model Registry integration for model versioning and deployment
4. Generate training report with visualizations (bar charts, scatter plots)
5. Extract and log feature importance for interpretable models
6. Add support for model ensembling (stacking, voting, blending)
7. Implement custom scoring metrics (MAE, MAPE, R² adjusted)
8. Add support for multi-objective optimization (Pareto front)
9. Implement stratified CV for imbalanced datasets
10. Add model calibration and confidence intervals
11. Support incremental/online learning for large datasets
12. Add learning curve visualization for training diagnostics
13. Implement automated feature selection during training
14. Add support for neural network models (scikit-learn MLPRegressor)
15. Generate model cards with metadata and performance summary

## Design Patterns Used

1. **Frozen Dataclass**: Immutable configuration with `@dataclass(frozen=True)`
2. **Factory Classmethod**: `from_yaml()` for config instantiation
3. **Template Method**: `evaluate_model()` orchestrates sub-methods
4. **Strategy Pattern**: Configurable model selection criterion
5. **Chain of Responsibility**: Private methods build results sequentially
6. **Facade Pattern**: `ModelTrainer` simplifies complex training workflow
7. **Iterator Pattern**: `train_all_models()` iterates through model dictionary

## Related Documents
- `config/model_training_config.yaml` - Training configuration
- `src/components/model_trainer.py` - Model training component implementation
- `src/steps/model_training_step.py` - ZenML step definitions
- `src/pipeline/train_pipeline.py` - Pipeline orchestration
- `docs/adr/feature_engineering.md` - Upstream feature engineering architecture
- `docs/adr/data_validation.md` - Upstream data validation architecture
- `docs/adr/data_ingestion.md` - Data ingestion architecture
- `docs/developer-guide.md` - Coding patterns and conventions
- `docs/008-mlops-design.md` - MLOps architecture and ZenML integration

## References
- **sklearn Documentation**: Model APIs, metrics, cross-validation
- **ZenML Documentation**: Step patterns, artifact management, model serialization
- **MLflow Documentation**: Experiment tracking, model registry (future integration)

---

**Last Updated:** 2026-11-03  
**Maintainer:** Joseph Ohigwere Adamu

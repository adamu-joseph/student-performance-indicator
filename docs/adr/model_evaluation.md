# Model Evaluation Architecture

## Status
Implemented (Refactored 2026-11-03)

## Context
The student performance prediction system requires comprehensive model evaluation to assess trained model performance, compute diagnostic metrics, analyze residuals, perform segment analysis, and validate against acceptance thresholds. The evaluation process must generate predictions, calculate metrics (R², MAE, RMSE), detect outliers, analyze performance across score ranges, and save human-readable reports.

The model evaluation pipeline must integrate seamlessly with ZenML's artifact management system, following the project's established architecture: **configuration → component → step → pipeline**.

## Decision
Implement a modular, focused model evaluation process using ZenML pipeline orchestration. Each layer has a single, well-defined responsibility, and artifacts (models, arrays, results) flow automatically through ZenML's artifact store without manual file I/O.

## Architecture

### Layer 1: Configuration (`config/model_evaluation_config.yaml`)

**Purpose**: Define evaluation metrics, acceptance thresholds, and analysis settings

**Structure**:
```yaml
config:
  output_dir: artifacts/evaluation
  generate_plots: true
  save_predictions: true

metrics:
  - r2_score
  - mean_absolute_error
  - root_mean_squared_error

thresholds:
  min_r2_score: 0.60
  max_mae: 5.0
  max_rmse: 7.0

residual_analysis:
  bins: 30
  outlier_threshold: 3.0
  segment_ranges:
    low: [55, 65]
    medium: [65, 75]
    high: [75, 101]
```

**Responsibilities**:
- Define output directory for JSON reports and CSV predictions
- Specify evaluation metrics to compute (R², MAE, RMSE)
- Set acceptance thresholds for model deployment
- Configure residual analysis (bins, outlier detection threshold)
- Define score ranges for segment analysis (low/medium/high performance)

### Layer 2: Component (`components/model_evaluation.py`)

**Purpose**: Encapsulate evaluation logic in reusable, testable classes

**Classes**:

#### `ModelEvaluationConfig` (Frozen Dataclass)
- Immutable configuration loaded from YAML
- Validates config file structure on load
- Provides type-safe access to evaluation settings
- **Fields**:
  - `output_dir`, `generate_plots`, `save_predictions`
  - `metrics` (tuple of metric names)
  - `thresholds` (dict of metric → threshold)
  - `residual_analysis` (dict with bins, outlier_threshold, segment_ranges)

#### `ModelEvaluation` (Evaluator Class)
- **`__init__(config: ModelEvaluationConfig)`**: Initialize with validated config
- **Public methods** (orchestration):
  - **`evaluate_model(model, x_test, y_test, model_name) -> tuple[dict, np.ndarray]`**: Orchestrate complete evaluation (53 lines)
  - **`compute_metrics(y_true, y_pred) -> dict[str, float]`**: Compute all configured metrics (16 lines)
  - **`analyze_residuals(y_true, y_pred) -> dict[str, Any]`**: Residual statistics and outlier detection (39 lines)
  - **`segment_analysis(y_true, y_pred) -> dict[str, dict]`**: Performance across score ranges (37 lines)
  - **`check_thresholds(metrics) -> dict[str, bool]`**: Validate against acceptance thresholds (37 lines)
  - **`save_predictions(y_true, y_pred, model_name) -> Path`**: Save predictions to CSV (27 lines)
  - **`save_evaluation_report(results, model_name) -> Path`**: Save results to JSON (16 lines)

- **2 Private methods** (single-responsibility):
  - **`_calculate_single_metric(metric_name, y_true, y_pred) -> float`**: Calculate one metric (15 lines)
  - **`_generate_predictions(model, x_test) -> np.ndarray`**: Generate predictions (10 lines)

**Design Principles**:
- Each method has single, clear responsibility
- Methods are focused (10-53 lines each)
- No model loading from files (accepts fitted model artifact)
- Returns results and predictions - caller decides action
- Private methods extract reusable functionality

**Evaluation Pipeline Structure**:
```python
evaluate_model() [orchestrator]
  ├─ _generate_predictions()    # Generate predictions using model
  ├─ compute_metrics()           # Calculate R², MAE, RMSE
  │   └─ _calculate_single_metric() × 3  # Per metric calculation
  ├─ analyze_residuals()         # Residual statistics & outliers
  ├─ segment_analysis()          # Performance by score range
  └─ check_thresholds()          # Validate against thresholds
```

**Evaluation Results Structure**:
```python
{
    "model_name": "LinearRegression",
    "metrics": {
        "r2_score": 0.82,
        "mean_absolute_error": 5.8,
        "root_mean_squared_error": 7.2,
    },
    "residual_analysis": {
        "mean": 0.02,
        "std": 7.15,
        "min": -18.5,
        "max": 22.3,
        "median": 0.1,
        "q25": -4.2,
        "q75": 4.5,
        "outlier_count": 8,
        "outlier_percentage": 4.0,
    },
    "segment_analysis": {
        "low": {"sample_count": 50, "r2_score": 0.75, "mae": 6.2, "rmse": 8.1},
        "medium": {"sample_count": 80, "r2_score": 0.85, "mae": 5.1, "rmse": 6.5},
        "high": {"sample_count": 70, "r2_score": 0.88, "mae": 5.5, "rmse": 7.0},
    },
    "threshold_checks": {
        "r2_score": True,   # 0.82 >= 0.60
        "mae": False,       # 5.8 > 5.0
        "rmse": False,      # 7.2 > 7.0
    },
    "all_thresholds_passed": False,
}
```

### Layer 3: Steps (`steps/model_evaluation_step.py`)

**Purpose**: Wrap component logic in ZenML steps for pipeline orchestration

**Steps**:

#### `model_evaluation_config_step(config_path?) -> ModelEvaluationConfig`
- Loads model evaluation configuration from YAML
- Returns validated config as ZenML artifact
- Handles file not found and parsing errors
- Uses default config path if not provided

#### `model_evaluation_step(model, x_test, y_test, model_name, config) -> tuple[3 artifacts]`
- Takes fitted model artifact directly from training step
- Takes array artifacts directly from feature engineering step
- Initializes `ModelEvaluation(config)` component
- Orchestrates full evaluation pipeline:
  1. Generate predictions using fitted model
  2. Compute evaluation metrics (R², MAE, RMSE)
  3. Analyze residuals and detect outliers
  4. Perform segment analysis across score ranges
  5. Check against acceptance thresholds
  6. Log all results with structured context
- Returns 3 artifacts:
  - `evaluation_results` (dict[str, Any])
  - `predictions` (np.ndarray)
  - `thresholds_passed` (bool)
- **No file loading** - receives model and arrays as artifacts
- **No file saving** - returns results, ZenML handles storage

#### `save_evaluation_report_step(evaluation_results, predictions, y_test, model_name, config) -> tuple[2 paths]`
- **Optional step** for human readability
- Saves evaluation results as formatted JSON
- Saves predictions as CSV with residuals and absolute errors
- Returns paths to JSON report and CSV file
- The results and predictions are already stored by ZenML as artifacts
- This provides convenient JSON/CSV exports for inspection
- Default outputs:
  - `artifacts/evaluation/<model>_evaluation.json`
  - `artifacts/evaluation/<model>_predictions.csv`

**Key Design Decisions**:
- Steps receive and return **actual artifacts** (models, arrays, dicts), not paths
- ZenML automatically serializes and stores all artifacts
- Evaluation results are immediately available to next step (deployment decision)
- Steps focus on orchestration, not I/O

### Layer 4: Pipeline (`pipeline/train_pipeline.py`)

**Purpose**: Orchestrate model evaluation steps in the training pipeline

**Integration**:
```python
# Step 8.1: Load model evaluation configuration
logger.info("Pipeline Step 8.1: Loading Model Evaluation Configuration")
if model_evaluation_config:
    evaluation_config = model_evaluation_config_step(
        config_path=model_evaluation_config
    )
else:
    evaluation_config = model_evaluation_config_step()  # Default config

# Step 8.2: Evaluate model performance
logger.info("Pipeline Step 8.2: Evaluating Model Performance")
evaluation_results, predictions, thresholds_passed = model_evaluation_step(
    model=best_model,        # Model artifact from training step
    x_test=x_test,           # Array artifact from feature engineering
    y_test=y_test,           # Array artifact from feature engineering
    model_name=best_model_name,
    config=evaluation_config,
)

# Step 8.3: Save evaluation report and predictions (optional JSON/CSV export)
logger.info("Pipeline Step 8.3: Saving Evaluation Report and Predictions")
evaluation_report_path, predictions_path = save_evaluation_report_step(
    evaluation_results=evaluation_results,
    predictions=predictions,
    y_test=y_test,
    model_name=best_model_name,
    config=evaluation_config,
)
```

**Artifact Flow**:
```
Model Training Step
      ↓
  (best_model, best_model_name, training_results) as artifacts
      ↓
Feature Engineering Step (from earlier)
      ↓
  (x_test, y_test) as np.ndarray artifacts
      ↓
Model Evaluation Config Step → evaluation_config (ModelEvaluationConfig artifact)
      ↓
Model Evaluation Step → 3 artifacts:
  - evaluation_results (dict[str, Any])
  - predictions (np.ndarray)
  - thresholds_passed (bool)
      ↓
Save Evaluation Report Step → 2 artifacts:
  - evaluation_report_path (Path to JSON)
  - predictions_path (Path to CSV)
      ↓
Deployment Decision (future)
```

## Refactoring Changes

### Configuration Layer Changes
**No changes** - Configuration already well-structured with metrics, thresholds, and analysis settings

### Component Layer Changes
**Before**:
- Constructor took `config_path` and called `from_yaml()` internally
- `evaluate_model()` expected `model_path: Path` - loaded model from file
- Manual model loading with `load_object(model_path)` broke artifact flow
- `compute_metrics()` had repetitive if statements for each metric
- `_resolve_path()` function was outside class

**After**:
1. **Constructor updated** (line 94):
   - Changed: `__init__(config_path)` → `__init__(config: ModelEvaluationConfig)`
   - Now accepts config object like other components
   - Matches pattern from DataValidation, FeatureEngineering, ModelTrainer

2. **Added `_generate_predictions()` method** (lines 267-277):
   - Single responsibility: generate predictions using fitted model
   - Extracted from inline code in `evaluate_model()`
   - 10 lines, focused

3. **Added `_calculate_single_metric()` method** (lines 103-118):
   - Single responsibility: calculate one evaluation metric
   - Extracted from repetitive if statements
   - Handles unknown metrics gracefully
   - 15 lines, focused

4. **Refactored `compute_metrics()` method** (lines 120-135):
   - Before: 30 lines with repetitive if/compute/log pattern
   - After: 16 lines using loop over configured metrics
   - Delegates to `_calculate_single_metric()`
   - More maintainable and extensible

5. **Refactored `evaluate_model()` signature** (lines 279-331):
   - Before: `evaluate_model(model_path, x_test, y_test, model_name) -> dict`
   - After: `evaluate_model(model, x_test, y_test, model_name) -> tuple[dict, np.ndarray]`
   - Now accepts fitted model artifact directly (no file loading)
   - Returns both results dict and predictions array
   - Removed `load_object()` call - accepts artifact from ZenML
   - Added `_generate_predictions()` call for clarity

6. **Removed import**: `from utils.utils import load_object` - no longer needed

**Method Size Breakdown**:
- `evaluate_model`: 53 lines (orchestrator)
- `compute_metrics`: 16 lines (loop-based)
- `analyze_residuals`: 39 lines (focused)
- `segment_analysis`: 37 lines (focused)
- `check_thresholds`: 37 lines (focused)
- New `_generate_predictions`: 10 lines (extracted)
- New `_calculate_single_metric`: 15 lines (extracted)

### Step Layer Changes
**Before**:
- Expected file paths: `model_path`, `x_test_path`, `y_test_path`
- Manually loaded arrays with `np.load(x_test_path)`
- Manually loaded model with `load_object(model_path)`
- Duplicated model loading and prediction (lines 122-126)
- No separate config loading step
- No separate save step

**After**:
1. **Added `model_evaluation_config_step()`** (lines 18-51):
   - Loads and validates config from YAML
   - Returns `ModelEvaluationConfig` artifact
   - Follows same pattern as other config steps

2. **Refactored `model_evaluation_step()`** (lines 54-151):
   - Before: `(model_path, x_test_path, y_test_path, model_name, config_path)`
   - After: `(model, x_test, y_test, model_name, config)`
   - Now accepts artifacts directly (no paths)
   - Removed manual loading code
   - No duplication of model operations
   - Returns 3 artifacts: results, predictions, thresholds_passed

3. **Added `save_evaluation_report_step()`** (lines 154-200):
   - Optional JSON/CSV export for human inspection
   - Takes artifacts from evaluation step
   - Returns paths to saved files
   - Follows same pattern as `save_training_report_step()`

4. **Updated `__all__`**:
   - Exported all 3 step functions

### Pipeline Layer Changes
**Before**:
```python
# Model evaluation commented out - incomplete refactoring
# TODO: Refactor model evaluation to accept model artifact and arrays directly
# logger.warning("Model evaluation step needs refactoring to accept artifacts")
```

**After**:
```python
# Step 8.1: Load config
evaluation_config = model_evaluation_config_step(...)

# Step 8.2: Evaluate model (receives artifacts directly)
evaluation_results, predictions, thresholds_passed = model_evaluation_step(
    model=best_model,     # ✓ Direct artifact from training
    x_test=x_test,        # ✓ Direct artifact from feature engineering
    y_test=y_test,        # ✓ Direct artifact from feature engineering
    model_name=best_model_name,
    config=evaluation_config,
)

# Step 8.3: Save report and predictions
evaluation_report_path, predictions_path = save_evaluation_report_step(...)
```

**Pipeline now complete** - all steps from ingestion through evaluation implemented

## Evaluation Process

### 1. Prediction Generation
- **Method**: `_generate_predictions(model, x_test)`
- **Process**: Call `model.predict(x_test)` on fitted model
- **Output**: Array of predicted target values

### 2. Metrics Computation
- **Method**: `compute_metrics(y_true, y_pred)`
- **Metrics**:
  - **R² Score**: Coefficient of determination (goodness of fit, 0-1, higher is better)
  - **MAE**: Mean Absolute Error (average absolute difference, lower is better)
  - **RMSE**: Root Mean Squared Error (square root of MSE, lower is better)
- **Process**: Loop through configured metrics, calculate each using `_calculate_single_metric()`
- **Output**: Dictionary mapping metric names to computed values

### 3. Residual Analysis
- **Method**: `analyze_residuals(y_true, y_pred)`
- **Statistics**:
  - Central tendency: mean, median
  - Dispersion: std, min, max, q25, q75
  - Outlier detection: count and percentage beyond threshold (default 3σ)
- **Outlier Detection**: `|residual| > outlier_threshold × std`
- **Purpose**: Assess prediction error distribution and identify problematic predictions
- **Output**: Dictionary with residual statistics

### 4. Segment Analysis
- **Method**: `segment_analysis(y_true, y_pred)`
- **Segments**: Low (55-65), Medium (65-75), High (75-101) score ranges
- **Per Segment**:
  - Sample count
  - R² score (segment-specific fit)
  - MAE (segment-specific error)
  - RMSE (segment-specific error)
- **Purpose**: Identify if model performs differently across score ranges
- **Output**: Dictionary mapping segment names to metrics

### 5. Threshold Validation
- **Method**: `check_thresholds(metrics)`
- **Checks**:
  - R² ≥ min_r2_score (default 0.60)
  - MAE ≤ max_mae (default 5.0)
  - RMSE ≤ max_rmse (default 7.0)
- **Output**: Dictionary mapping checks to pass/fail status
- **Deployment Gate**: If `all_thresholds_passed=False`, model should not be deployed

### 6. Report Generation
- **Format**: JSON (evaluation results) + CSV (predictions)
- **Locations**:
  - `artifacts/evaluation/<model>_evaluation.json`
  - `artifacts/evaluation/<model>_predictions.csv`
- **JSON Contents**: All evaluation results (metrics, residuals, segments, thresholds)
- **CSV Contents**: true_value, predicted_value, residual, absolute_error per sample

## Error Handling

**Configuration Errors**:
- FileNotFoundError: Config file not found
- ValueError: Invalid YAML syntax or missing required fields

**Evaluation Errors**:
- ValueError: Metric calculation failure (shape mismatch, NaN values)
- KeyError: Unknown metric name in config
- Exception: Model prediction failure

**Exception Flow**:
```
Component → Returns results dict with computed values
     ↓
Step → Logs metrics/residuals/segments, propagates exceptions for critical errors
     ↓
Pipeline → Catches exceptions, logs error, halts execution
```

**Graceful Degradation**:
- Unknown metrics logged as warning, return 0.0
- Empty segments logged as warning, skipped
- Threshold failures don't halt pipeline (reported in results)

## Consequences

### Positive
- **Modular**: Each evaluation task has dedicated method (10-53 lines)
- **Artifact-native**: Full integration with ZenML's artifact management
- **No manual I/O**: ZenML handles all serialization and storage
- **Type-safe**: Frozen dataclasses provide compile-time guarantees
- **Focused components**: Single-responsibility methods
- **Traceable**: All artifacts versioned and tracked by ZenML
- **Comprehensive**: Metrics, residuals, segments, thresholds in one pass
- **Deployment-ready**: Threshold checks provide go/no-go decision
- **Segment insights**: Identifies performance variance across score ranges
- **Outlier detection**: Flags problematic predictions for investigation
- **Human-readable**: Optional JSON/CSV exports for external tools
- **Configurable**: All metrics and thresholds externalized to YAML

### Negative
- **Fixed metrics**: Only R², MAE, RMSE supported (no custom metrics)
- **Fixed segments**: Score ranges hardcoded in config (not data-driven)
- **No visualizations**: Reports are text/numeric only (no plots)
- **No feature importance**: Cannot explain which features drive predictions
- **No calibration**: No assessment of prediction confidence/uncertainty
- **Single threshold logic**: AND-based (all must pass) - no priority ranking
- **Memory constraints**: Loads entire test set into memory

## Assumptions

1. **Fitted model artifact**: Model from training step is fitted and ready to predict
2. **Array artifact flow**: Feature engineering returns `np.ndarray`, not paths
3. **Consistent shapes**: `x_test` and `y_test` have matching sample counts
4. **Regression task**: All metrics assume continuous numeric target
5. **Non-empty test set**: At least some samples in each segment
6. **Threshold validity**: Configured thresholds are domain-appropriate
7. **Segment ranges**: Score ranges in config cover all test samples
8. **Outlier definition**: 3σ is appropriate threshold for this domain
9. **No data leakage**: Test set never used for training or validation
10. **Model serialization**: ZenML can serialize and deserialize the model artifact
11. **Prediction format**: Model returns 1D array matching `y_test` shape
12. **Deployment decision**: Thresholds represent production deployment readiness

## Remaining Issues

1. **Limited metrics**: Only R², MAE, RMSE - no custom metrics (MAPE, R² adjusted, etc.)
   - **Impact**: Cannot measure domain-specific error characteristics
   - **Workaround**: Manually compute custom metrics post-pipeline
   - **Future**: Add custom metric plugin system

2. **No visualizations**: Reports are text-only (no residual plots, Q-Q plots, etc.)
   - **Impact**: Harder to diagnose model issues visually
   - **Workaround**: Manually plot using saved predictions CSV
   - **Future**: Add matplotlib/seaborn plot generation step

3. **Fixed segment ranges**: Score ranges hardcoded in config (not percentile-based)
   - **Impact**: Segments may be imbalanced if data distribution shifts
   - **Workaround**: Update config based on EDA
   - **Future**: Support dynamic segmentation (quartiles, deciles, k-means)

4. **No feature importance**: Cannot explain which features drive predictions
   - **Impact**: Black-box model, harder to debug and trust
   - **Workaround**: Use model-specific importance extraction post-evaluation
   - **Future**: Integrate SHAP values or permutation importance

5. **No calibration metrics**: No assessment of prediction confidence
   - **Impact**: Cannot quantify prediction uncertainty
   - **Workaround**: Manually compute prediction intervals
   - **Future**: Add calibration curves and uncertainty quantification

6. **Single threshold logic**: All thresholds must pass (AND-based)
   - **Impact**: Cannot express "R² is critical, MAE is nice-to-have"
   - **Workaround**: Manually review threshold_checks dict
   - **Future**: Support threshold priorities and weighted scoring

7. **No statistical tests**: No significance tests for residuals (normality, homoscedasticity)
   - **Impact**: Cannot formally validate model assumptions
   - **Workaround**: Manually perform tests using residuals
   - **Future**: Add Shapiro-Wilk, Breusch-Pagan tests

8. **Memory constraints**: Loads entire test set (predictions + residuals) into memory
   - **Impact**: May fail for very large test sets
   - **Workaround**: Sample test set for evaluation
   - **Future**: Support streaming evaluation for large datasets

## Future Enhancements

1. Add custom metric plugin system (MAPE, R² adjusted, quantile loss)
2. Generate visualizations (residual plot, Q-Q plot, prediction vs actual scatter)
3. Support dynamic segmentation (percentile-based, k-means clustering)
4. Integrate feature importance (SHAP values, permutation importance)
5. Add calibration curves and uncertainty quantification
6. Support threshold priorities and weighted scoring
7. Add statistical tests for residuals (normality, homoscedasticity)
8. Generate comprehensive HTML evaluation dashboard
9. Support streaming evaluation for large test sets
10. Add cross-model comparison report (compare multiple models side-by-side)
11. Implement fairness metrics (group fairness, disparate impact)
12. Add time-series specific metrics (MASE, SMAPE) for temporal data
13. Support custom segment definitions via callback functions
14. Generate model card with evaluation summary and limitations
15. Add A/B test readiness checks (segment performance thresholds)

## Design Patterns Used

1. **Frozen Dataclass**: Immutable configuration with `@dataclass(frozen=True)`
2. **Factory Classmethod**: `from_yaml()` for config instantiation
3. **Template Method**: `evaluate_model()` orchestrates sub-methods
4. **Strategy Pattern**: Configurable metrics and thresholds
5. **Iterator Pattern**: `compute_metrics()` loops through metric list
6. **Facade Pattern**: `ModelEvaluation` simplifies complex evaluation workflow
7. **Builder Pattern**: Results dictionary built incrementally

## Related Documents
- `config/model_evaluation_config.yaml` - Evaluation configuration
- `src/components/model_evaluation.py` - Model evaluation component implementation
- `src/steps/model_evaluation_step.py` - ZenML step definitions
- `src/pipeline/train_pipeline.py` - Pipeline orchestration
- `docs/adr/model_training.md` - Upstream model training architecture
- `docs/adr/feature_engineering.md` - Upstream feature engineering architecture
- `docs/adr/data_validation.md` - Data validation architecture
- `docs/developer-guide.md` - Coding patterns and conventions
- `docs/008-mlops-design.md` - MLOps architecture and ZenML integration

## References
- **sklearn Documentation**: Metrics API, model prediction interface
- **ZenML Documentation**: Step patterns, artifact management, model serialization
- **Statistical References**: Residual analysis, outlier detection, segment analysis

---

**Last Updated:** 2026-11-03  
**Maintainer:** Joseph Ohigwere Adamu

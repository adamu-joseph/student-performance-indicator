# Feature Engineering Architecture

Status: Accepted

## Context
The student performance prediction system requires comprehensive feature engineering to transform raw, validated and cleaned data into model-ready numerical arrays. The transformation process must handle categorical encoding, numeric scaling, and train/test splitting while maintaining reproducibility and traceability.

The feature engineering pipeline must integrate seamlessly with ZenML's artifact management system, following the project's established architecture: **configuration → component → step → pipeline**.

## Decision
Implement a modular, focused feature engineering process using ZenML pipeline orchestration. Each layer has a single, well-defined responsibility, and artifacts (DataFrames, arrays, preprocessor) flow automatically through ZenML's artifact store without manual file I/O.

## Architecture

### Layer 1: Configuration (`config/feature_engineering_config.yaml`)

**Purpose**: Define transformation rules, encoding strategies, and split parameters

**Structure**:
```yaml
config:
  target_column: Exam_Score
  test_size: 0.2
  random_state: 42

encoding:
  ordinal:
    Parental_Involvement: [Low, Medium, High]
    Access_to_Resources: [Low, Medium, High]
    # ... (5 ordinal mappings with natural order)
  
  nominal:
    Peer_Influence: [Negative, Neutral, Positive]
    Parental_Education_Level: [High School, College, Postgraduate]
    # ... (3 nominal mappings without natural order)
  
  binary:
    Extracurricular_Activities: [No, Yes]
    Internet_Access: [No, Yes]
    # ... (5 binary mappings)

imputation:
  missing_indicator_columns:
    - Teacher_Quality
    - Parental_Education_Level
    - Distance_from_Home

scaling:
  method: RobustScaler
  columns:
    - Hours_Studied
    - Attendance
    - Sleep_Hours
    - Previous_Scores
    - Tutoring_Sessions
    - Physical_Activity
```

**Responsibilities**:
- Define train/test split ratio and random seed
- Specify encoding strategy per categorical column type
- Define scaling method and target numeric columns
- Provide ordered categories for ordinal/nominal encoders

### Layer 2: Component (`components/feature_engineering.py`)

**Purpose**: Encapsulate transformation logic in reusable, testable classes

**Classes**:

#### `FeatureEngineeringConfig` (Frozen Dataclass)
- Immutable configuration loaded from YAML
- Validates config file structure on load
- Provides type-safe access to transformation rules
- **Fields**:
  - `test_size`, `random_state`, `target_column`
  - `ordinal_mappings`, `nominal_mappings`, `binary_mappings`
  - `scaling_columns`, `scaling_method`
  - `missing_indicator_columns`
- **Removed fields** (refactoring): `input_dir`, `output_dir` (ZenML handles storage)

- **Class methods**:
  - **`from_yaml(config_path) -> FeatureEngineeringConfig`**: Factory method to load config from YAML

- **Static/helper methods**:
  - **`_validate_config_path(path) -> None`**: Validates that config file exists, raises FileNotFoundError if missing
  - **`_load_config(path) -> dict`**: Loads and parses YAML file, raises ValueError on parse errors
  - **`_extract_config_sections(raw) -> dict`**: Extracts config, encoding, scaling, and imputation sections from raw YAML
  - **`_validate_config_sections(sections) -> None`**: Validates required keys present in config section
  - **`_extract_encoding_mappings(encoding) -> tuple`**: Parses ordinal, nominal, and binary mappings from encoding section, returns (ordinal_mappings, nominal_mappings, binary_mappings)

#### `FeatureEngineering` (Transformer Class)
- **`__init__(config: FeatureEngineeringConfig)`**: Initialize with validated config
- **Public methods** (orchestration):
  - **`split_data(data) -> (X_train, X_test, y_train, y_test)`**: Split into train/test
  - **`create_missing_indicators(data) -> DataFrame`**: Add binary *_missing columns
  - **`build_preprocessor(x_train) -> ColumnTransformer`**: Build sklearn pipeline (orchestrator)
  - **`fit_transform(x_train, x_test) -> (X_train_arr, X_test_arr, preprocessor)`**: Apply transformations
  - **`get_feature_names(preprocessor) -> list[str]`**: Extract feature names from fitted preprocessor

- **6 Private methods** (single-responsibility):
  - **`_get_scaler() -> scaler`**: Get scaler instance from config
  - **`_build_numeric_pipeline(x_train, scaler) -> transformer | None`**: Standard numeric features
  - **`_build_tutoring_pipeline(x_train, scaler) -> transformer | None`**: Log-transformed Tutoring_Sessions
  - **`_build_ordinal_pipeline(x_train) -> transformer | None`**: Ordinal encoding pipeline
  - **`_build_nominal_pipeline(x_train) -> transformer | None`**: One-hot encoding for nominal
  - **`_build_binary_pipeline(x_train) -> transformer | None`**: One-hot encoding for binary

**Design Principles**:
- Each method returns a transformer tuple `(name, pipeline, columns)` or `None`
- Methods are focused and single-responsibility
- `build_preprocessor()` orchestrates smaller builder methods
- No side effects (no file I/O, no exceptions raised for missing columns)
- Returns transformers and arrays - caller decides action

**Transformation Pipeline Structure**:
```python
ColumnTransformer([
    ("numeric", Pipeline([imputer, scaler]), numeric_cols),
    ("tutoring", Pipeline([imputer, log_transform, scaler]), ["Tutoring_Sessions"]),
    ("ordinal", Pipeline([imputer, OrdinalEncoder]), ordinal_cols),
    ("nominal", Pipeline([imputer, OneHotEncoder]), nominal_cols),
    ("binary", Pipeline([imputer, OneHotEncoder(drop='if_binary')]), binary_cols),
    ("indicators", "passthrough", indicator_cols),
], remainder="drop")
```

### Layer 3: Steps (`steps/feature_engineering_step.py`)

**Purpose**: Wrap component logic in ZenML steps for pipeline orchestration

**Steps**:

#### `feature_engineering_config_step(config_path?) -> FeatureEngineeringConfig`
- Loads feature engineering configuration from YAML
- Returns validated config as ZenML artifact
- Handles file not found and parsing errors
- Uses default config path if not provided

#### `feature_engineering_step(data, config) -> tuple[5 artifacts]`
- Takes DataFrame artifact directly from validation step
- Initializes `FeatureEngineering(config)` component
- Orchestrates full transformation pipeline:
  1. Split data into train/test
  2. Create missing indicators
  3. Build preprocessor
  4. Fit on training data, transform both sets
  5. Convert Series to numpy arrays
- Returns 5 artifacts:
  - `x_train` (np.ndarray)
  - `x_test` (np.ndarray)
  - `y_train` (np.ndarray)
  - `y_test` (np.ndarray)
  - `preprocessor` (ColumnTransformer - fitted)
- **No file loading** - receives DataFrame as artifact
- **No file saving** - returns arrays, ZenML handles storage

**Key Design Decisions**:
- Steps receive and return **actual artifacts** (DataFrames, arrays, preprocessor), not paths
- ZenML automatically serializes and stores all artifacts
- Preprocessor is fitted and ready for both training and inference
- Steps focus on orchestration, not I/O

### Layer 4: Pipeline (`pipeline/train_pipeline.py`)

**Purpose**: Orchestrate feature engineering steps in the training pipeline

**Integration**:
```python
# Step 6.1: Load feature engineering configuration
if feature_engineering_config:
    fe_config = feature_engineering_config_step(
        config_path=feature_engineering_config
    )
else:
    fe_config = feature_engineering_config_step()  # Default config

# Step 6.2: Transform features
x_train, x_test, y_train, y_test, preprocessor = feature_engineering_step(
    data=cleaned_data,   # DataFrame artifact from validation step
    config=fe_config     # Config artifact from step 6.1
)
```

**Artifact Flow**:
```
Validation Step (data_validation_check_step)
      ↓
  cleaned_data (pd.DataFrame artifact)
      ↓
Feature Config Step → fe_config (FeatureEngineeringConfig artifact)
      ↓
Feature Engineering Step → 5 artifacts:
  - x_train (np.ndarray) - training features
  - x_test (np.ndarray) - test features
  - y_train (np.ndarray) - training labels
  - y_test (np.ndarray) - test labels
  - preprocessor (ColumnTransformer) - fitted pipeline
      ↓
Model Training Step
```

## Refactoring Changes

### Component Layer Changes
**Before**:
- Constructor took `config_path` and called `from_yaml()` internally
- Config had unused `input_dir` and `output_dir` fields
- Unused `_resolve_path()` helper function
- `build_preprocessor()` was 185 lines doing too much (all pipeline building logic)
- Critical logging for missing Tutoring_Sessions column
- Config validation logic was incomplete and had scoping issues

**After**:
- Constructor accepts `config: FeatureEngineeringConfig` object (matches DataValidation pattern)
- Removed unused `input_dir`, `output_dir`, and `_resolve_path()`
- `build_preprocessor()` is now a 30-line orchestrator
- Broke down into 6 focused private methods for pipeline building:
  - `_get_scaler()` - Get scaler from config (15 lines)
  - `_build_numeric_pipeline()` - Build numeric pipeline (20 lines)
  - `_build_tutoring_pipeline()` - Build tutoring pipeline (25 lines)
  - `_build_ordinal_pipeline()` - Build ordinal pipeline (25 lines)
  - `_build_nominal_pipeline()` - Build nominal pipeline (25 lines)
  - `_build_binary_pipeline()` - Build binary pipeline (25 lines)
- Added 5 helper methods for config loading and validation:
  - `_validate_config_path()` - Validates file existence (5 lines)
  - `_load_config()` - Loads and parses YAML safely (10 lines)
  - `_extract_config_sections()` - Extracts main config sections (8 lines)
  - `_validate_config_sections()` - Validates required keys (15 lines)
  - `_extract_encoding_mappings()` - Parses encoding mappings with proper handling of dict/list formats (20 lines)
- Warning for missing Tutoring_Sessions (not critical - returns None)
- Each method has single responsibility and proper type hints
- Fixed variable scoping issues in `from_yaml()` - proper data flow through helper methods

### Implementation Details

**`from_yaml()` Flow**:
```python
1. Convert config_path to Path object
2. _validate_config_path(path) → checks file exists
3. _load_config(path) → returns raw dict from YAML
4. _extract_config_sections(raw) → returns {config, encoding, scaling, imputation}
5. _validate_config_sections(sections) → validates required keys
6. _extract_encoding_mappings(encoding) → returns (ordinal, nominal, binary) mappings
7. Construct FeatureEngineeringConfig with extracted values
```

**Encoding Mappings Extraction**:
- Handles both list format: `[Low, Medium, High]` and dict format: `{Low: 0, Medium: 1, High: 2}`
- Extracts keys if dict, converts to list if already list
- Returns three separate dictionaries for ordinal, nominal, and binary features
- Each dictionary maps column name to ordered list of categories

### Step Layer Changes
**Before**:
- `__new__` hack to bypass constructor and set config directly
- Missing proper imports (`numpy`, `ColumnTransformer`)
- Return type annotations didn't match actual artifacts
- Config step not in exports

**After**:
- Proper instantiation: `FeatureEngineering(config)`
- Added all required imports
- Correct return type annotations for all 5 artifacts
- Config step added to `__all__`
- Removed fragile `__new__` pattern

### Pipeline Layer Changes
**Before**:
```python
# Feature engineering commented out - incomplete refactoring
```

**After**:
```python
# Step 6.1: Load config
fe_config = feature_engineering_config_step(config_path)

# Step 6.2: Transform features (receives DataFrame directly)
x_train, x_test, y_train, y_test, preprocessor = feature_engineering_step(
    data=cleaned_data,  # ✓ Direct artifact
    config=fe_config    # ✓ Direct artifact
)
```

## Feature Transformations

### 1. Train/Test Splitting
- **Ratio**: 80% train, 20% test (configurable via `test_size`)
- **Reproducibility**: Fixed `random_state=42`
- **Stratification**: Not used (continuous target variable)
- **Output**: 4 DataFrames/Series (X_train, X_test, y_train, y_test)

### 2. Missing Value Indicators
- **Columns**: `Teacher_Quality`, `Parental_Education_Level`, `Distance_from_Home`
- **Transformation**: Create binary `*_missing` columns (1 if NaN, 0 otherwise)
- **Rationale**: EDA shows missing groups score at/below lowest category → missingness is predictive
- **Placement**: Applied before preprocessing, passed through without transformation

### 3. Numeric Feature Scaling

#### Standard Numeric Columns
- **Columns**: `Hours_Studied`, `Attendance`, `Sleep_Hours`, `Previous_Scores`, `Physical_Activity`
- **Pipeline**: Impute (median) → Scale (RobustScaler)
- **Imputation**: Median strategy (robust to outliers)
- **Scaling**: RobustScaler (uses IQR, robust to outliers)

#### Tutoring_Sessions (Special Handling)
- **Column**: `Tutoring_Sessions`
- **Pipeline**: Impute (median) → Log1p Transform → Scale (RobustScaler)
- **Log Transform**: `np.log1p(x)` reduces right skewness
- **Rationale**: EDA shows right-skewed distribution (many zeros, few high values)

### 4. Ordinal Encoding (Natural Order)
- **Columns**: 
  - `Parental_Involvement` (Low → Medium → High)
  - `Access_to_Resources` (Low → Medium → High)
  - `Motivation_Level` (Low → Medium → High)
  - `Family_Income` (Low → Medium → High)
  - `Teacher_Quality` (Low → Medium → High)
- **Pipeline**: Impute (most_frequent) → OrdinalEncoder
- **Encoding**: Maps categories to 0, 1, 2 preserving order
- **Unknown handling**: `use_encoded_value=-1` for unseen categories

### 5. Nominal Encoding (One-Hot)
- **Columns**:
  - `Peer_Influence` (Negative, Neutral, Positive)
  - `Parental_Education_Level` (High School, College, Postgraduate)
  - `Distance_from_Home` (Far, Moderate, Near)
- **Pipeline**: Impute (most_frequent) → OneHotEncoder
- **Encoding**: Creates N binary columns (drops one if binary)
- **Unknown handling**: `ignore` - all zeros for unseen categories
- **Output**: Dense arrays (`sparse_output=False`)

### 6. Binary Encoding (One-Hot with Drop)
- **Columns**:
  - `Extracurricular_Activities` (No, Yes)
  - `Internet_Access` (No, Yes)
  - `School_Type` (Public, Private)
  - `Learning_Disabilities` (No, Yes)
  - `Gender` (Female, Male)
- **Pipeline**: Impute (most_frequent) → OneHotEncoder(drop='if_binary')
- **Drop strategy**: Automatically drops one column per binary feature (avoids multicollinearity)
- **Output**: 1 column per binary feature

### 7. Passthrough
- **Columns**: `*_missing` indicator columns
- **Transformation**: None - passed through as-is
- **Purpose**: Preserve binary missingness signals

## Error Handling

**Configuration Errors**:
- FileNotFoundError: Config file not found
- ValueError: Invalid YAML syntax or missing required fields
- ValueError: Unknown scaling method

**Transformation Errors**:
- ValueError: Target column not found in data
- KeyError: Required column missing from DataFrame
- TypeError: Data type mismatch

**Exception Flow**:
```
Component → Returns None for missing optional transformers
     ↓
Step → Logs warnings, propagates exceptions for critical errors
     ↓
Pipeline → Catches exceptions, logs error, halts execution
```

## Consequences

### Positive
- **Modular**: Each transformation type has dedicated builder method
- **Artifact-native**: Full integration with ZenML's artifact management
- **No manual I/O**: ZenML handles all serialization and storage
- **Type-safe**: Frozen dataclasses provide compile-time guarantees
- **Focused components**: Single-responsibility methods (15-30 lines each)
- **Traceable**: All artifacts versioned and tracked by ZenML
- **Reproducible**: Random seed fixed, transformations deterministic
- **Reusable preprocessor**: Fitted preprocessor can be used for inference
- **Flexible encoding**: Support for ordinal, nominal, and binary strategies
- **Missing signal preservation**: Indicator columns capture predictive missingness

### Negative
- **Fixed schema**: Expected columns must be defined at config time
- **No dynamic feature engineering**: No automated interaction/polynomial features
- **Memory constraints**: Loads entire dataset into memory (no streaming)
- **No feature selection**: All configured features included (no importance filtering)
- **Binary categories**: Preprocessor learns categories from training data only

## Assumptions

1. **DataFrame artifact flow**: Validation step returns `pd.DataFrame`, not path
2. **Target column completeness**: No missing values in target (validated earlier)
3. **Fixed schema**: Expected columns defined in config, not inferred
4. **Categorical order matters**: Ordinal encodings reflect semantic order (Low→Medium→High)
5. **ZenML artifact management**: Arrays and preprocessor passed through return values
6. **Preprocessor persistence**: ZenML automatically serializes ColumnTransformer
7. **Train/test distribution**: Assumes similar distributions (no drift detection)
8. **Missing indicators**: Missingness is informative for specified columns only

## Remaining Issues

1. **No feature selection**: All features included regardless of importance
2. **No automated feature engineering**: No polynomial/interaction features
3. **No drift detection**: No comparison of train vs test distributions
4. **No feature versioning**: Feature schema changes not tracked separately from pipeline
5. **Binary category fitting**: OneHotEncoder may fail on unseen categories in production

## Future Enhancements

1. Add feature importance-based selection post-training
2. Implement automated feature engineering (polynomial, interactions, aggregations)
3. Add feature store registration for reuse across pipelines
4. Support incremental/online fitting for large datasets
5. Add feature drift detection comparing train vs test distributions
6. Generate feature engineering report with distributions and statistics
7. Add target encoding for high-cardinality categoricals
8. Implement time-based splitting for temporal data
9. Add feature versioning and schema evolution tracking
10. Support custom transformer plugins via config

## Design Patterns Used

1. **Frozen Dataclass**: Immutable configuration with `@dataclass(frozen=True)`
2. **Factory Classmethod**: `from_yaml()` for config instantiation
3. **Builder Pattern**: Private methods build pipeline components
4. **Strategy Pattern**: Configurable scaler and encoder selection
5. **Pipeline Pattern**: sklearn Pipeline for sequential transformations
6. **Transformer Pattern**: ColumnTransformer for parallel feature transformations
7. **Template Method**: `build_preprocessor()` orchestrates builder methods

## Related Documents
- `config/feature_engineering_config.yaml` - Transformation rules configuration
- `src/components/feature_engineering.py` - Feature engineering component implementation
- `src/steps/feature_engineering_step.py` - ZenML step definitions
- `src/pipeline/train_pipeline.py` - Pipeline orchestration
- `docs/adr/data_validation.md` - Upstream data validation architecture
- `docs/adr/data_ingestion.md` - Data ingestion architecture
- `docs/developer-guide.md` - Coding patterns and conventions

## References
- **EDA Report**: `docs/adr/eda_report.md` - Justification for encoding strategies
- **sklearn Documentation**: Pipeline, ColumnTransformer, encoders, scalers
- **ZenML Documentation**: Step patterns, artifact management

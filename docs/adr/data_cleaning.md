# Data Cleaning Architecture

Status: Implemented

## Context

After data validation confirms the dataset meets quality thresholds, the student performance prediction system requires data cleaning to prepare the dataset for feature engineering. The cleaning process must:

- Handle missing values appropriately
- Remove duplicate records
- Handle outliers based on validation rules
- Apply data type corrections
- Prepare the dataset for downstream feature engineering

The cleaning pipeline must integrate seamlessly with ZenML's artifact management system, following the project's established architecture: **configuration → component → step → pipeline**.

## Decision

Implement a modular data cleaning process using ZenML pipeline orchestration. Each layer has a single, well-defined responsibility, and artifacts flow automatically through ZenML's artifact store without manual file I/O.

## Architecture

### Layer 1: Configuration (`config/data_cleaning_config.yaml`)

**Purpose**: Define cleaning strategies, thresholds, and transformation rules

**Responsibilities**:

- Define missing value imputation strategies per column type
- Specify duplicate removal criteria
- Configure outlier handling methods
- Define data type corrections
- Set output configuration

### Layer 2: Component (`components/data_cleaning.py`)

**Purpose**: Encapsulate cleaning logic in reusable, testable functions

**Classes**:

#### `DataCleaningConfig` (Frozen Dataclass)

- Immutable configuration loaded from YAML
- Validates config file structure on load
- Provides type-safe access to cleaning rules
- Fields:
  - `missing_value_strategies`: Dict mapping column types to imputation strategies
  - `duplicate_handling`: Strategy for duplicate removal
  - `outlier_handling`: Method for outlier treatment
  - `type_corrections`: Dict mapping columns to target types
  - `output_dir`: Directory for optional cleaning reports

#### `DataCleaning` (Cleaner Class)

- **`__init__(config: DataCleaningConfig)`**: Initialize with validated config
- **`clean(data: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]`**: Main entry point - orchestrates all cleaning operations
- **`_handle_missing_values(data) -> pd.DataFrame`**: Apply imputation strategies
- **`_remove_duplicates(data) -> pd.DataFrame`**: Remove duplicate records
- **`_handle_outliers(data) -> pd.DataFrame`**: Handle outliers using configured method
- **`_correct_types(data) -> pd.DataFrame`**: Apply data type corrections
- **`_generate_report(original, cleaned) -> dict`**: Generate cleaning summary statistics

**Design Principles**:

- Each cleaning method is focused and single-responsibility
- Methods transform the DataFrame and track changes
- Returns both cleaned data and detailed report
- Non-destructive: original data remains unchanged

**Cleaning Report Structure**:
```python
{
    "original_shape": tuple,
    "cleaned_shape": tuple,
    "rows_removed": int,
    "missing_values_handled": {
        "column_name": {"strategy": str, "count": int}
    },
    "duplicates_removed": int,
    "outliers_handled": {
        "column_name": {"method": str, "count": int}
    },
    "types_corrected": {
        "column_name": {"from": str, "to": str}
    },
    "cleaning_summary": str
}
```

### Layer 3: Steps (`steps/data_cleaning_step.py`)

**Purpose**: Wrap component logic in ZenML steps for pipeline orchestration

**Steps**:

#### `data_cleaning_config_step(config_path) -> DataCleaningConfig`

- Loads cleaning configuration from YAML
- Returns validated config as ZenML artifact
- Handles file not found and parsing errors

#### `data_cleaning_step(config, data) -> tuple[pd.DataFrame, dict]`

- Takes DataFrame artifact directly from validation step
- Initializes `DataCleaning` component with config
- Runs all cleaning operations
- Returns cleaned DataFrame and cleaning report as ZenML artifacts
- **No file loading** - receives DataFrame as artifact
- **No file saving** - returns DataFrame, ZenML handles storage

#### `save_cleaning_report_step(cleaning_report, output_dir?) -> Path`

- **Optional step** for human readability
- Saves cleaning report as formatted JSON
- Returns path to JSON file
- The report dict is already stored by ZenML as artifact
- This provides a convenient JSON export for inspection

**Key Design Decisions**:

- Steps receive and return **actual artifacts** (DataFrames, dicts, configs), not file paths
- ZenML automatically serializes and stores artifacts
- Steps focus on orchestration, not I/O
- Cleaning operations are chained in a specific order for consistency

### Layer 4: Pipeline (`pipeline/train_pipeline.py`)

**Purpose**: Orchestrate cleaning steps in the training pipeline

**Artifact Flow**:
```
Data Ingestion Step
      ↓
  raw_data (pd.DataFrame artifact)
      ↓
Data Validation Step → validation_report (dict artifact)
      ↓
Cleaning Config Step → cleaning_config (DataCleaningConfig artifact)
      ↓
Data Cleaning Step → cleaned_data (pd.DataFrame artifact)
                  → cleaning_report (dict artifact)
      ↓
Save Cleaning Report Step (optional) → cleaning_report.json (Path artifact)
      ↓
Feature Engineering Step
```

## Cleaning Operations

### 1. Missing Value Handling

**Strategies by column type**:
- **Numeric columns**: Median imputation (robust to outliers)
- **Categorical columns**: Mode imputation (most frequent value)
- **Target column**: No imputation (already validated to have no missing values)

**Process**:
- Compute statistics before imputation
- Apply strategy per column based on data type
- Track number of values imputed per column
- Log imputation actions

### 2. Duplicate Removal

**Strategy**: Remove exact duplicate rows
- Keep first occurrence
- Remove subsequent duplicates
- Track number of duplicates removed
- Log duplicate removal

**Edge cases**:
- No duplicates: Dataset unchanged
- All columns identical: Keep one row

### 3. Outlier Handling

**Method**: IQR (Interquartile Range) method for numeric columns
- Calculate Q1, Q3, and IQR per numeric column
- Define outliers as values outside [Q1 - 1.5*IQR, Q3 + 1.5*IQR]
- **Treatment options**:
  - `cap`: Cap outliers to boundary values (default)
  - `remove`: Remove rows with outliers
  - `none`: No outlier handling

**Scope**: Applied only to numeric columns (excluding target column)

### 4. Data Type Correction

**Corrections**:
- Convert columns to specified types from config
- Handle conversion errors gracefully
- Log successful and failed conversions

**Common corrections**:
- String to numeric
- Numeric to categorical
- Date string to datetime

## Error Handling

**Configuration Errors**:
- FileNotFoundError: Config file not found
- ValueError: Invalid YAML syntax or missing required fields

**Cleaning Errors**:
- ValueError: Invalid strategy or method specified
- TypeError: Data type conversion failures
- Warnings logged for non-critical issues

**Exception Flow**:
```
Component → Applies cleaning operations, logs warnings
     ↓
Step → Returns cleaned data and report
     ↓
Pipeline → Continues with cleaned data artifact
```

## Consequences

### Positive
- **Modular**: Each cleaning operation is independent and testable
- **Artifact-native**: Full integration with ZenML's artifact management
- **No manual I/O**: ZenML handles all serialization and storage
- **Type-safe**: Frozen dataclasses provide compile-time guarantees
- **Focused components**: Single-responsibility functions
- **Traceable**: All artifacts versioned and tracked by ZenML
- **Reproducible**: Cleaning rules version-controlled in YAML
- **Transparent**: Detailed report of all cleaning operations

### Negative
- **Fixed strategies**: Cannot dynamically adjust strategies based on data patterns
- **No interactive review**: Cleaning is automatic without human review step
- **Outlier rigidity**: IQR method may not suit all distributions

## Assumptions

1. **Validated data**: Cleaning receives data that passed validation checks
2. **Target completeness**: Target column has no missing values (validated earlier)
3. **Numeric outliers only**: Outlier handling applies only to numeric columns
4. **Strategy completeness**: All columns have a defined cleaning strategy
5. **Type safety**: Data types are consistent with validation schema

## Distinctions from Data Validation

**Data Validation**:
- **Purpose**: Check if data meets quality requirements
- **Action**: Pass/fail decision, halts pipeline on failure
- **Output**: Validation report (no data transformation)

**Data Cleaning**:
- **Purpose**: Transform data to meet quality requirements
- **Action**: Active data transformation
- **Output**: Cleaned DataFrame + cleaning report
- **Timing**: Occurs AFTER validation confirms basic quality

**Non-duplication**:
- Validation identifies problems
- Cleaning fixes problems
- Cleaning does NOT repeat validation checks
- Cleaning assumes validation has already passed

## Future Enhancements

1. Add statistical imputation methods (KNN, MICE)
2. Implement domain-specific outlier detection
3. Add feature-specific cleaning rules
4. Support custom cleaning functions via plugins
5. Add data quality scoring pre/post cleaning
6. Implement interactive cleaning review mode
7. Add cleaning operation versioning

## Related Documents

- `config/data_cleaning_config.yaml` - Cleaning rules configuration
- `src/components/data_cleaning.py` - Cleaning component implementation
- `src/steps/data_cleaning_step.py` - ZenML step definitions
- `src/pipeline/train_pipeline.py` - Pipeline orchestration
- `docs/adr/data_validation.md` - Upstream data validation architecture
- `docs/adr/data_ingestion.md` - Data ingestion architecture

**Last Updated:** 5th-11-2026  
**Maintainer:** Joseph Ohigwere Adamu

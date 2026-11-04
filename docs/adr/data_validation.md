# Data Validation Architecture

Status: Accepted


## Context

The student performance prediction system requires comprehensive data validation to ensure dataset quality before feature engineering and model training. The validation process must verify schema compliance, data types, missing value thresholds, numeric ranges, categorical values, and target column integrity.

The validation pipeline must integrate seamlessly with ZenML's artifact management system, following the project's established architecture: **configuration → component → step → pipeline**.

## Decision

Implement a modular, focused data validation process using ZenML pipeline orchestration. Each layer has a single, well-defined responsibility, and artifacts flow automatically through ZenML's artifact store without manual file I/O.

## Architecture

### Layer 1: Configuration (`config/data_validation_config.yaml`)

**Purpose**: Define validation rules, thresholds, and expected data characteristics

**Responsibilities**:
- Define expected schema (columns, data types)
- Specify expected categorical values
- Set quality thresholds (missing percentages, row counts)
- Define numeric value ranges from EDA
- Configure output directories

### Layer 2: Component (`components/data_validation.py`)

**Purpose**: Encapsulate validation logic in reusable, testable functions

**Classes**:

#### `DataValidationConfig` (Frozen Dataclass)

- Immutable configuration loaded from YAML
- Validates config file structure on load
- Provides type-safe access to validation rules

#### `DataValidation` (Validator Class)

- **`__init__(config: DataValidationConfig)`**: Initialize with validated config
- **`validate(data: pd.DataFrame) -> dict[str, Any]`**: Main entry point - orchestrates all checks
- **`_validate_row_count(data) -> dict`**: Check minimum row threshold
- **`_validate_schema(data) -> dict`**: Verify expected columns and data types
- **`_validate_missing(data) -> dict`**: Check missing value percentages
- **`_validate_ranges(data) -> dict`**: Validate numeric columns within expected ranges
- **`_validate_categories(data) -> dict`**: Verify categorical values match expected set
- **`_validate_target(data) -> dict`**: Ensure target column exists, is numeric, has no nulls

**Design Principles**:

- Each validation method is focused and single-responsibility
- Methods return structured dicts with `passed` flag and detailed results
- Returns validation status instead of raising - caller decides action

**Validation Report Structure**:
```python
{
    "row_count": {"passed": bool, "row_count": int, "minimum_required": int},
    "schema": {"passed": bool, "missing_columns": list, "extra_columns": list, "type_issues": list},
    "missing_values": {"passed": bool, "columns_with_missing": dict, "threshold_violations": dict},
    "numeric_ranges": {"passed": bool, "violations": dict},
    "categorical_values": {"passed": bool, "violations": dict},
    "target": {"passed": bool, "missing_count": int, "is_numeric": bool, "min": float, "max": float},
    "passed": bool  # Overall pass/fail
}
```

### Layer 3: Steps (`steps/data_validation_step.py`)

**Purpose**: Wrap component logic in ZenML steps for pipeline orchestration

**Steps**:

#### `data_validation_config_step(config_path) -> DataValidationConfig`

- Loads validation configuration from YAML
- Returns validated config as ZenML artifact
- Handles file not found and parsing errors

#### `data_validation_check_step(config, data) -> dict[str, Any]`

- Takes DataFrame artifact directly from ingestion step
- Initializes `DataValidation` component with config
- Runs all validation checks
- Returns validation report as ZenML artifact
- Raises `ValueError` if validation fails (halts pipeline)
- **No file loading** - receives DataFrame as artifact
- **No file saving** - returns dict, ZenML handles storage

#### `save_validation_report_step(validation_report, output_dir?) -> Path`

- **Optional step** for human readability
- Saves validation report as formatted JSON
- Returns path to JSON file
- The report dict is already stored by ZenML as artifact
- This provides a convenient JSON export for inspection

**Key Design Decisions**:

- **Removed** `data_loading_step` - redundant with ZenML artifact flow
- Steps receive and return **actual artifacts** (DataFrames, dicts, configs), not file paths
- ZenML automatically serializes and stores artifacts
- Steps focus on orchestration, not I/O

### Layer 4: Pipeline (`pipeline/train_pipeline.py`)

**Purpose**: Orchestrate validation steps in the training pipeline

**Artifact Flow**:
```
Ingestion Step
      ↓
  cleaned_data (pd.DataFrame artifact)
      ↓
Validation Config Step → validation_config (DataValidationConfig artifact)
      ↓
Validation Check Step → validation_report (dict artifact)
      ↓
Save Report Step (optional) → validation_report.json (Path artifact)
      ↓
Feature Engineering Step
```

## Refactoring Changes

### Component Layer Changes

**Before**:

- `load_and_validate(dataset_path)` method mixed data loading with validation
- `validate()` raised exceptions on failure
- Component handled both I/O and validation logic

**After**:

- Removed `load_and_validate()` - data loading handled by ZenML artifacts
- `validate()` returns report with status - no exceptions
- Component focused purely on validation logic
- Single responsibility: validate a DataFrame and return results

### Step Layer Changes

**Before**:
- `data_loading_step` loaded DataFrame from CSV path
- `data_validation_check_step` returned report AND validator object
- `save_validation_report_step` imported but not implemented
- Steps passed file paths between each other

**After**:

- **Removed** `data_loading_step` - DataFrame already available as artifact
- `data_validation_check_step` takes DataFrame directly, returns report only
- `save_validation_report_step` properly implemented for optional JSON export
- Steps pass actual artifacts (DataFrames, dicts), not paths
- ZenML handles all artifact serialization and storage

### Pipeline Layer Changes

**Before**:

```python
validation_config = data_validation_config_step(...)
loaded_data = data_loading_step(dataset_path=cleaned_data)  # ❌ Redundant
validation_report, validator = data_validation_check_step(...)  # ❌ Extra return
validation_report_path = save_validation_report_step(report, validator)  # ❌ Missing impl
```

**After**:

```python
validation_config = data_validation_config_step(...)
validation_report = data_validation_check_step(config, cleaned_data)  # ✓ Direct artifact
validation_report_path = save_validation_report_step(validation_report)  # ✓ Optional JSON
```

## Validation Checks

### 1. Row Count Validation

- Ensures dataset has minimum required rows
- Threshold: `min_row_count` from config (default 100)

### 2. Schema Validation

- Verifies all expected columns exist
- Checks numeric columns have numeric dtypes
- Reports missing, extra, and type-mismatched columns

### 3. Missing Value Validation

- Computes missing percentage for each column
- Flags columns exceeding `max_missing_pct` threshold (default 5%)

### 4. Numeric Range Validation

- Validates numeric columns fall within expected ranges from EDA
- Compares actual min/max against configured bounds

### 5. Categorical Value Validation

- Checks categorical columns contain only expected values
- Reports any unexpected categories not in config

### 6. Target Column Validation

- Confirms target column exists
- Verifies target is numeric type
- Ensures no missing values in target
- Reports target min/max for sanity check

## Error Handling

**Configuration Errors**:
- FileNotFoundError: Config file not found
- ValueError: Invalid YAML syntax or missing required fields

**Validation Errors**:
- ValueError: Raised by step when validation checks fail
- Pipeline halts on validation failure
- Failed checks logged with structured context

**Exception Flow**:
```
Component → Returns report with passed=False
     ↓
Step → Checks report["passed"], raises ValueError if False
     ↓
Pipeline → Catches ValueError, logs error, halts execution
```

## Consequences

### Positive
- **Modular**: Each validation check is independent and testable
- **Artifact-native**: Full integration with ZenML's artifact management
- **No manual I/O**: ZenML handles all serialization and storage
- **Type-safe**: Frozen dataclasses provide compile-time guarantees
- **Focused components**: Single-responsibility functions
- **Traceable**: All artifacts versioned and tracked by ZenML
- **Reproducible**: Validation rules version-controlled in YAML

### Negative
- **Pipeline coupling**: Validation failure halts entire pipeline
- **No partial validation**: All-or-nothing - cannot proceed with warnings
- **JSON export optional**: Must explicitly call save step for human-readable report

## Assumptions

1. **Cleaned data is already a DataFrame**: Ingestion step returns DataFrame artifact, not path
2. **Validation is binary**: Either all checks pass or pipeline halts (no warning-only mode)
3. **Target column completeness**: Target must have zero missing values (no imputation)
4. **Schema is fixed**: Expected columns defined at config time, not inferred
5. **Thresholds are static**: No dynamic threshold adjustment based on data distribution

## Remaining Issues

1. **Pipeline artifact flow**: Later steps (feature engineering) may still expect file paths instead of DataFrame artifacts - to be addressed in next refactoring
2. **No warning mode**: Cannot proceed with validation warnings - only errors
3. **No data profiling**: Validation checks are rule-based, not statistical profiling
4. **No drift detection**: No comparison against previous dataset versions

## Future Enhancements

1. Add statistical validation checks (distribution tests, outlier detection)
2. Implement warning vs error severity levels
3. Add data drift detection comparing current vs previous runs
4. Generate data quality dashboard with visualization
5. Support incremental validation for large datasets
6. Add custom validation rule plugins

## Related Documents

- `config/data_validation_config.yaml` - Validation rules configuration
- `src/components/data_validation.py` - Validation component implementation
- `src/steps/data_validation_step.py` - ZenML step definitions
- `src/pipeline/train_pipeline.py` - Pipeline orchestration
- `docs/adr/data_ingestion.md` - Upstream data ingestion architecture

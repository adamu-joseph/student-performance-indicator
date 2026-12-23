# Test Suite Documentation

This directory contains comprehensive pytest tests for the student performance indicator data pipeline.

## Test Structure

```
tests/
├── conftest.py                          # Shared fixtures and test utilities
├── test_data_ingestion_component.py     # Tests for data ingestion component
├── test_data_ingestion_step.py          # Tests for data ingestion ZenML steps
├── test_data_validation_component.py    # Tests for data validation component
├── test_data_validation_step.py         # Tests for data validation ZenML steps
├── test_data_cleaning_component.py      # Tests for data cleaning component
├── test_data_cleaning_step.py           # Tests for data cleaning ZenML steps
└── test_logger.py                       # Tests for logging utilities
```

## Running Tests

### Run All Tests
```bash
pytest tests/
```

### Run Specific Test File
```bash
pytest tests/test_data_ingestion_component.py
pytest tests/test_data_validation_component.py
pytest tests/test_data_cleaning_component.py
```

### Run Tests with Coverage
```bash
pytest tests/ --cov=src --cov-report=html
```

### Run Tests with Verbose Output
```bash
pytest tests/ -v
```

### Run Specific Test Class
```bash
pytest tests/test_data_ingestion_component.py::TestDataIngestionConfig
```

### Run Specific Test Function
```bash
pytest tests/test_data_ingestion_component.py::TestDataIngestionConfig::test_from_yaml_loads_valid_config
```

## Test Coverage

### Data Ingestion Tests (37 tests)

#### Component Tests (`test_data_ingestion_component.py`)
- **TestDataIngestionConfig**: Configuration loading and validation
  - Valid YAML loading
  - Error handling (nonexistent file, invalid YAML, missing fields)
  - Immutability (frozen dataclass)
  
- **TestDataIngestion**: Core ingestion functionality
  - CSV file ingestion
  - Unsupported file type handling
  - Nonexistent file handling
  - Source validation
  - Metadata extraction
  - Empty file handling
  - Data type preservation

#### Step Tests (`test_data_ingestion_step.py`)
- **TestDataIngestionConfigStep**: Config loading step
  - Successful loading
  - Error handling
  - Default path usage
  
- **TestDataAcquisitionStep**: Data acquisition step
  - Successful acquisition
  - DataIngestion object return
  - Error handling (invalid source, unsupported type, missing file)
  
- **TestCollectMetadataStep**: Metadata collection step
  - Metadata extraction
  - Value correctness
  - Field completeness
  
- **TestDataIngestionPipelineIntegration**: End-to-end tests
  - Full pipeline flow
  - Large dataset handling

### Data Validation Tests (45 tests)

#### Component Tests (`test_data_validation_component.py`)
- **TestDataValidationConfig**: Configuration loading
  - Valid YAML loading
  - Category parsing
  - Numeric range parsing
  - Error handling
  - Immutability
  
- **TestDataValidation**: Validation functionality
  - Report structure
  - Valid data validation
  - Row count validation
  - Schema validation (missing columns, type issues)
  - Missing value detection
  - Numeric range validation
  - Categorical value validation
  - Target column validation
  - Extra columns handling
  - Empty DataFrame handling

#### Step Tests (`test_data_validation_step.py`)
- **TestDataValidationConfigStep**: Config loading step
  - Successful loading
  - Error handling
  - Field completeness
  
- **TestDataValidationCheckStep**: Validation check step
  - Successful validation
  - Report structure
  - Validation failure handling
  - Column validation
  - Type mismatch detection
  - Target issue detection
  - Edge case handling
  
- **TestSaveValidationReportStep**: Report saving step
  - JSON file creation
  - Content validity
  - Directory creation
  - Default path usage
  - Report overwriting
  
- **TestDataValidationPipelineIntegration**: End-to-end tests
  - Full pipeline flow
  - Invalid data handling
  - Various data issues

### Data Cleaning Tests (52 tests)

#### Component Tests (`test_data_cleaning_component.py`)
- **TestDataCleaningConfig**: Configuration loading
  - Valid YAML loading
  - Outlier exclusion parsing
  - Validation settings parsing
  - Error handling
  - Immutability
  
- **TestDataCleaning**: Cleaning functionality
  - Return value structure
  - Missing value imputation (median, mode)
  - Duplicate removal
  - Outlier handling (IQR-based capping)
  - Target exclusion from outlier handling
  - Comprehensive report generation
  - Clean data preservation
  - Type corrections
  - Post-cleaning validation
  - Original DataFrame immutability
  - Cleaning summary accuracy

#### Step Tests (`test_data_cleaning_step.py`)
- **TestDataCleaningConfigStep**: Config loading step
  - Successful loading
  - Error handling
  - Default path usage
  - Field completeness
  
- **TestDataCleaningStep**: Cleaning step
  - Successful cleaning
  - Return value structure
  - Missing value handling
  - Duplicate removal
  - Outlier handling
  - Insufficient data error
  - Data quality preservation
  - Clean data handling
  - Statistics logging
  
- **TestSaveCleaningReportStep**: Report saving step
  - JSON file creation
  - Content validity
  - Directory creation
  - Default path usage
  - Report overwriting
  
- **TestDataCleaningPipelineIntegration**: End-to-end tests
  - Full pipeline flow
  - Data quality improvement
  - Various data issues
  - Integration with validation

## Fixtures

### Shared Fixtures (`conftest.py`)

#### DataFrames
- `sample_dataframe`: Clean test data (10 rows, all columns)
- `sample_dataframe_with_issues`: Data with missing values, duplicates, and outliers

#### File System
- `temp_config_dir`: Temporary directory for config files
- `temp_data_dir`: Temporary directory for data files
- `sample_csv_file`: Temporary CSV file with sample data

#### Configuration Files
- `data_ingestion_config_file`: Temporary ingestion config YAML
- `data_validation_config_file`: Temporary validation config YAML
- `data_cleaning_config_file`: Temporary cleaning config YAML

#### Configuration Dictionaries
- `data_ingestion_config_dict`: Ingestion config structure
- `data_validation_config_dict`: Validation config structure
- `data_cleaning_config_dict`: Cleaning config structure

## Test Categories

### Unit Tests
Test individual functions and methods in isolation:
- Config loading
- Data transformations
- Validation checks
- Cleaning operations

### Integration Tests
Test interactions between components:
- Pipeline step sequences
- Config → Component → Step flow
- Data flow through multiple steps

### Error Handling Tests
Test graceful failure and error messages:
- Missing files
- Invalid YAML
- Invalid data
- Edge cases

### Edge Case Tests
Test boundary conditions:
- Empty DataFrames
- Minimum row counts
- Single-value columns
- All-missing columns

## Test Data

### Sample Data Characteristics
- **Rows**: 10 (clean), 12 (with issues)
- **Numeric Columns**: Hours_Studied, Attendance, Sleep_Hours, Previous_Scores, Tutoring_Sessions, Physical_Activity, Exam_Score
- **Categorical Columns**: Parental_Involvement, Access_to_Resources, Extracurricular_Activities, Motivation_Level, Internet_Access, Family_Income, Teacher_Quality, School_Type, Peer_Influence, Learning_Disabilities, Parental_Education_Level, Distance_from_Home, Gender

### Data Issues (in sample_dataframe_with_issues)
- **Missing Values**: 2 in Hours_Studied, 1 in Sleep_Hours, 1 in Parental_Involvement
- **Duplicates**: 1 duplicate row
- **Outliers**: 200 in Hours_Studied (expected range 1-44), 15 in Sleep_Hours (expected range 4-10)

## Assertions

Tests verify:
- ✅ Data types are correct
- ✅ Data structures match expectations
- ✅ Transformations produce expected results
- ✅ Errors are raised with appropriate messages
- ✅ Edge cases are handled gracefully
- ✅ Reports contain all required fields
- ✅ Configurations are immutable
- ✅ Original data is not modified
- ✅ Files are created in correct locations

## Continuous Integration

These tests are designed to be run in CI/CD pipelines:
```yaml
# Example GitHub Actions workflow
- name: Run tests
  run: |
    pytest tests/ --cov=src --cov-report=xml
    
- name: Upload coverage
  uses: codecov/codecov-action@v3
```

## Writing New Tests

When adding new tests, follow these guidelines:

1. **Use descriptive names**: `test_validates_data_successfully` not `test_1`
2. **One assertion focus per test**: Test one thing at a time
3. **Use fixtures**: Reuse setup code from conftest.py
4. **Test error cases**: Don't just test the happy path
5. **Document with docstrings**: Explain what the test verifies
6. **Keep tests independent**: Tests should not depend on each other
7. **Use parametrize for variants**: Test multiple inputs with `@pytest.mark.parametrize`

### Example Test Template
```python
def test_feature_does_expected_thing(fixture_name: FixtureType) -> None:
    """Test that feature performs expected behavior under normal conditions."""
    # Arrange
    input_data = setup_test_data()
    
    # Act
    result = function_under_test(input_data)
    
    # Assert
    assert result == expected_value
    assert isinstance(result, ExpectedType)
```

## Troubleshooting

### Tests Failing Due to Missing Files
Ensure you're running tests from the project root:
```bash
cd /path/to/student-performance-indicator
pytest tests/
```

### Import Errors
Add the src directory to PYTHONPATH:
```bash
export PYTHONPATH="${PYTHONPATH}:${PWD}/src"
pytest tests/
```

Or install the package in development mode:
```bash
pip install -e .
pytest tests/
```

### Temporary File Cleanup
Pytest automatically cleans up temporary files created by fixtures. If tests are leaving artifacts:
```bash
pytest tests/ --basetemp=/tmp/pytest-temp
```

## Test Statistics

- **Total Test Files**: 7
- **Total Tests**: ~134 tests
- **Test Coverage Target**: > 85%
- **Average Test Execution Time**: < 2 seconds per test file

## Additional Resources

- [pytest Documentation](https://docs.pytest.org/)
- [pytest Fixtures Guide](https://docs.pytest.org/en/stable/fixture.html)
- [ZenML Testing Guide](https://docs.zenml.io/how-to/debug-and-solve-issues)

**Last Updated**: 5th-11-2026  
**Maintainer**: Joseph Ohigwere Adamu

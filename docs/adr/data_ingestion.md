# Data Ingestion Architecture

Status: Implemented

## Context

The student performance prediction system requires a robust data ingestion pipeline to acquire and prepare raw student performance data for downstream ML tasks. The pipeline must handle configuration management and metadata tracking.

## Decision

Implement a multi-step data ingestion process using ZenML pipeline orchestration, broken into discrete steps with clear separation of concerns.

## Architecture

### 1. Configuration Loading (`data_ingestion_config_step`)

**Purpose**: Load and validate ingestion settings from YAML configuration

**Responsibilities**:

- Load configuration from YAML file using `DataIngestionConfig.from_yaml()`
- Validate required fields:
  - `source`: Data source type (currently supports `device` only)
  - `input_path`: Path to the dataset file
  - `dataset_version`: Version identifier for dataset tracking
  - `supported_file_types`: Allowed file formats (e.g., `.csv`)
  - `target_column`: Name of the prediction target column
  - `dtype_target`: Data type of the target column
- Resolve relative paths from project root
- Validate data source is `device` (local file system)
- Confirm input path exists

**Output**: Validated `DataIngestionConfig` object

### 2. Data Acquisition (`data_acquisition_step`)

**Purpose**: Read raw data from the local file system

**Responsibilities**:
- Validate file type against supported formats from config
- Read CSV files into pandas DataFrame
- Handle unsupported file types with descriptive errors
- Log acquisition activity

**Input**: `DataIngestionConfig` object  
**Output**: Raw pandas DataFrame, DataIngestion object

### 3. Metadata Collection (`collect_metadata_step`)

**Purpose**: Capture ingestion metadata for versioning and tracking

**Responsibilities**:
- Extract metadata from configuration:
  - Source type
  - Input path
  - Dataset version
  - Target column name
  - Target data type
- Format metadata as dictionary for downstream logging

**Input**: DataIngestion object  
**Output**: Metadata dictionary

## Data Flow

```
YAML Config → Config Loading → Data Acquisition → Metadata Collection
     ↓              ↓                  ↓                    ↓                    ↓
   Validate     DataIngestionConfig   Raw DataFrame    Metadata Dict
                                                           + Shape
```

## Constraints

### Current Limitations

1. **Data source**: Only supports local file system (`device`), no remote sources
2. **File formats**: Hardcoded to CSV via `pd.read_csv()`
3. **Target handling**: Assumes single target column only

## Consequences

### Positive

- **Modularity**: Clear separation of concerns across pipeline steps
- **Traceability**: Metadata collection enables dataset versioning
- **ZenML integration**: Steps are cacheable and trackable
- **Error handling**: Descriptive errors with logging at each stage

### Negative

- **Inflexibility**: Hardcoded to CSV and local files only
- **Memory constraints**: Loads entire dataset into memory (no streaming)
- **Single-file only**: Cannot batch-process multiple files

## Future Considerations

1. Add support for remote data sources (S3, GCS, URLs)
2. Support additional file formats (Parquet, JSON, Excel)
4. Add data profiling statistics to metadata
5. Implement streaming for large datasets
6. Support multi-file ingestion with concatenation

## Related Documents

- `src/components/data_ingestion.py` - Implementation
- `src/steps/data_ingestion_step.py` - ZenML step definitions
- `src/pipeline/train_pipeline.py` - Pipeline orchestration
- `config/data_ingestion_config.yaml` - Configuration schema

**Last Updated:** 4th-11-2026  
**Maintainer:** Joseph Ohigwere Adamu
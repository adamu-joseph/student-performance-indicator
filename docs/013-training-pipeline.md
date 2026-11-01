# Training Pipeline Documentation

Status: Accepted

**Last Updated:** 2026-10-31  
**Maintainer:** Adamu Joseph Ohigwere

---

## Overview

The training pipeline is the end-to-end ML workflow that transforms raw student performance data into a trained, validated model ready for deployment. It orchestrates five sequential steps using ZenML for experiment tracking, artifact versioning, and reproducibility.

---

## Pipeline Architecture

```
┌─────────────────────────┐
│   Data Ingestion        │  ← Load from device/Kaggle
└───────────┬─────────────┘
            │ dataset_path
            ▼
┌─────────────────────────┐
│   Data Validation       │  ← Schema & quality checks
└───────────┬─────────────┘
            │ validation_report
            ▼
┌─────────────────────────┐
│  Feature Engineering    │  ← Encoding, scaling, imputation
└───────────┬─────────────┘
            │ X_train, X_test, y_train, y_test, preprocessor
            ▼
┌─────────────────────────┐
│   Model Training        │  ← Train LinearRegression & KNNRegression
└───────────┬─────────────┘
            │ best_model, model_name, results
            ▼
┌─────────────────────────┐
│   Model Evaluation      │  ← R², MAE, RMSE + residual analysis
└─────────────────────────┘
```

---

## Pipeline Steps

### Step 1: Data Ingestion
**Component:** `data_ingestion_step`  
**Config:** `config/data_ingestion_config.yaml`

**Actions:**
- Loads raw dataset from local device or Kaggle
- Cleans and validates data
- Saves versioned dataset with SHA-256 checksum
- Generates metadata manifest

**Output:**
- `dataset_path` → Path to versioned CSV (e.g., `artifacts/data/processed/student_performance_v2.0.0.csv`)

### Step 2: Data Validation
**Component:** `data_validation_step`  
**Config:** `config/data_validation_config.yaml`

**Actions:**
- Validates row count (≥100 rows)
- Checks schema (expected columns and types)
- Validates missing values (≤5% threshold)
- Checks numeric ranges (e.g., Attendance: 60-100)
- Validates categorical values (13 categories)
- Validates target column (Exam_Score)

**Output:**
- `validation_report` → Path to JSON report with pass/fail results

**Raises:** `ValueError` if any validation fails

### Step 3: Feature Engineering
**Component:** `feature_engineering_step`  
**Config:** `config/feature_engineering_config.yaml`

**Actions:**
- Splits data into train/test (default 80/20)
- Creates missing value indicators
- Builds preprocessing pipeline:
  - Numeric: median imputation + robust scaling
  - Tutoring_Sessions: log1p transformation
  - Ordinal: most_frequent imputation + ordinal encoding
  - Nominal: most_frequent imputation + one-hot encoding
  - Binary: one-hot encoding with drop_if_binary
- Fits on training data, transforms both sets

**Output:**
- `x_train_path` → Training features (.npy)
- `x_test_path` → Test features (.npy)
- `y_train_path` → Training labels (.npy)
- `y_test_path` → Test labels (.npy)
- `preprocessor_path` → Fitted sklearn pipeline (.dill)

### Step 4: Model Training
**Component:** `model_training_step`  
**Config:** `config/model_training_config.yaml`

**Actions:**
- Initializes Linear Regression and KNN Regression
- Trains both models on training data
- Performs 5-fold cross-validation
- Computes metrics: R², MAE, MSE, RMSE (train & test)
- Selects best model based on test R²
- Saves best model and all results

**Output:**
- `best_model_path` → Trained model (.dill)
- `best_model_name` → Name of selected model (string)
- `training_results_path` → JSON with all model metrics

### Step 5: Model Evaluation
**Component:** `model_evaluation_step`  
**Config:** `config/model_evaluation_config.yaml`

**Actions:**
- Loads best model and generates predictions
- Computes R² Score, MAE, RMSE
- Performs residual analysis (mean, std, outliers)
- Segment analysis (low/medium/high score ranges)
- Validates against acceptance thresholds:
  - R² ≥ 0.60
  - MAE ≤ 5.0
  - RMSE ≤ 7.0
- Saves predictions and evaluation report

**Output:**
- `evaluation_report_path` → Detailed JSON report
- `predictions_path` → CSV with true/predicted/residuals
- `thresholds_passed` → Boolean (true if all thresholds met)

---

## Pipeline Variants

### 1. Full Training Pipeline (Configurable)
**Function:** `train_pipeline()`

Allows custom configuration paths for each step.

```python
from pipeline import train_pipeline

train_pipeline(
    data_ingestion_config="config/custom_ingestion.yaml",
    data_validation_config="config/custom_validation.yaml",
    feature_engineering_config="config/custom_features.yaml",
    model_training_config="config/custom_training.yaml",
    model_evaluation_config="config/custom_evaluation.yaml",
)
```

**Features:**
- Full control over all configurations
- Ideal for experimentation and hyperparameter tuning
- Custom data sources and model parameters

### 2. Quick Training Pipeline (Defaults)
**Function:** `quick_train_pipeline()`

Uses default configurations for all steps.

```python
from pipeline import quick_train_pipeline

quick_train_pipeline()
```

**Features:**
- Fastest setup (no config needed)
- Uses all default YAML files in `config/`
- Perfect for quick iterations and testing

---

## Running the Pipeline

### Method 1: Using the CLI Script (Recommended)

**Basic usage (quick pipeline):**
```bash
python run_pipeline.py --quick
```

**Full pipeline with defaults:**
```bash
python run_pipeline.py
```

**Custom configurations:**
```bash
python run_pipeline.py \
  --data-ingestion config/custom_ingestion.yaml \
  --model-training config/custom_training.yaml
```

**Enable ZenML UI tracking:**
```bash
python run_pipeline.py --enable-ui
```

**View all options:**
```bash
python run_pipeline.py --help
```

### Method 2: Direct Python Import

```python
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path.cwd() / "src"))

from pipeline import train_pipeline, quick_train_pipeline

# Option 1: Quick pipeline
quick_train_pipeline()

# Option 2: Full pipeline with custom configs
train_pipeline(
    data_ingestion_config="config/data_ingestion_config.yaml",
    model_training_config="config/model_training_config.yaml",
)
```

### Method 3: Jupyter Notebook

```python
# In a Jupyter cell
%load_ext autoreload
%autoreload 2

import sys
sys.path.insert(0, "../src")

from pipeline import quick_train_pipeline

# Run pipeline
quick_train_pipeline()
```

---

## Pipeline Artifacts

All artifacts are automatically saved and versioned by ZenML:

### Data Artifacts
```
artifacts/data/
├── processed/
│   ├── student_performance_v2.0.0.csv  # Versioned dataset
│   └── student_performance_v2.0.0.json # Metadata manifest
└── features/
    ├── X_train.npy                      # Training features
    ├── X_test.npy                       # Test features
    ├── y_train.npy                      # Training labels
    ├── y_test.npy                       # Test labels
    └── preprocessor.dill                # Fitted preprocessor
```

### Model Artifacts
```
artifacts/models/
├── linearregression_model.dill          # Trained Linear Regression
├── knnregression_model.dill             # Trained KNN Regression
└── training_results.json                # All model metrics
```

### Evaluation Artifacts
```
artifacts/evaluation/
├── linearregression_evaluation.json    # Detailed metrics
├── linearregression_predictions.csv    # Predictions
└── validation_report.json              # Data validation results
```

---

## ZenML Integration

### Enable ZenML Tracking

```bash
# Initialize ZenML (first time only)
zenml init

# Start ZenML dashboard
zenml up

# Run pipeline with tracking
python run_pipeline.py --enable-ui
```

### View Pipeline Runs

```bash
# List all pipeline runs
zenml pipeline runs list

# Get details of a specific run
zenml pipeline runs describe <RUN_ID>

# View artifacts
zenml artifact list
```

### Access Dashboard

Once `zenml up` is running:
- Open browser to `http://localhost:8237`
- View pipeline runs, artifacts, and lineage
- Compare model metrics across runs

---

## Configuration Files

All configurations are in `config/` directory:

| File | Purpose |
|------|---------|
| `data_ingestion_config.yaml` | Data source, paths, versioning |
| `data_validation_config.yaml` | Schema rules, thresholds |
| `feature_engineering_config.yaml` | Encoding, scaling, split ratio |
| `model_training_config.yaml` | Model hyperparameters, CV folds |
| `model_evaluation_config.yaml` | Metrics, thresholds, segments |

**Modifying configurations:**
1. Copy existing config: `cp config/X.yaml config/custom_X.yaml`
2. Edit values in `custom_X.yaml`
3. Run pipeline: `python run_pipeline.py --X config/custom_X.yaml`

---

## Pipeline Caching

ZenML automatically caches step outputs for faster re-runs.

**When cache is used:**
- Step inputs are identical to previous run
- Step configuration hasn't changed
- Step code is unchanged

**When cache is invalidated:**
- Input data changes
- Configuration changes
- Step code is modified

**Disable caching:**
```python
@pipeline(enable_cache=False)
def train_pipeline():
    ...
```

---

## Error Handling

### Common Errors and Solutions

**1. FileNotFoundError: Config not found**
```
Solution: Verify config file path exists
```

**2. ValueError: Data validation failed**
```
Solution: Check validation report at artifacts/reports/validation/validation_report.json
Fix: Review missing columns, type mismatches, or threshold violations
```

**3. ValueError: No models trained successfully**
```
Solution: Check training logs for model-specific errors
Fix: Verify data shapes, feature types, and model hyperparameters
```

**4. ValueError: All thresholds not passed**
```
Solution: Check evaluation report at artifacts/evaluation/*_evaluation.json
Fix: Review R², MAE, RMSE values against thresholds
```

### Debugging Tips

**Enable verbose logging:**
```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

**Inspect intermediate artifacts:**
```python
import numpy as np
import pandas as pd

# Load intermediate data
X_train = np.load("artifacts/data/features/X_train.npy")
print(f"Training shape: {X_train.shape}")

# Check validation report
import json
with open("artifacts/reports/validation/validation_report.json") as f:
    report = json.load(f)
    print(json.dumps(report, indent=2))
```

**Check ZenML logs:**
```bash
zenml pipeline runs logs <RUN_ID>
```

---

## Best Practices

### 1. Version Control
- Commit all config changes to git
- Tag successful model versions
- Document config rationale in commit messages

### 2. Experiment Tracking
- Use descriptive experiment names in configs
- Enable ZenML UI for visual tracking
- Log hyperparameter choices and results

### 3. Data Validation
- Always run validation before feature engineering
- Review validation reports for data quality issues
- Set appropriate thresholds for your use case

### 4. Model Selection
- Train multiple models for comparison
- Use cross-validation for robust evaluation
- Consider both performance and interpretability

### 5. Reproducibility
- Fix random seeds in all configs
- Document Python version and dependencies
- Save complete environment with `pip freeze > requirements.txt`

---

## Performance Optimization

### Faster Training
```yaml
# In model_training_config.yaml
config:
  cv_folds: 3          # Reduce from 5
  n_jobs: -1           # Use all CPU cores
```

### Smaller Dataset (Testing)
```yaml
# In data_validation_config.yaml
thresholds:
  min_row_count: 50    # Lower for testing
```

### Skip Expensive Steps (Development)
```python
# Comment out evaluation for faster iteration
# evaluation = model_evaluation_step(...)
```

---

## Production Checklist

Before deploying a trained model:

- [ ] Pipeline completed without errors
- [ ] Data validation passed all checks
- [ ] All evaluation thresholds met (R² ≥ 0.60, MAE ≤ 5.0, RMSE ≤ 7.0)
- [ ] Cross-validation R² within 0.05 of test R²
- [ ] Residual analysis shows no systematic bias
- [ ] Segment analysis balanced across low/medium/high scores
- [ ] Model saved and versioned correctly
- [ ] Evaluation report generated and reviewed
- [ ] ZenML run documented with tags/notes

---

## Next Steps

After successful training:

1. **Review Results**
   - Check `artifacts/evaluation/*_evaluation.json`
   - Analyze `artifacts/evaluation/*_predictions.csv`
   - Review segment performance

2. **Model Registry** (Future)
   - Register model in MLflow
   - Add model card with metrics
   - Tag as "staging" or "production"

3. **Deployment** (Future)
   - Package model with preprocessor
   - Create prediction API endpoint
   - Set up monitoring and alerts

4. **Iteration**
   - Adjust configurations based on results
   - Experiment with hyperparameters
   - Collect feedback from users

---

## References

### Internal Documentation
- [Architecture](./000-architecture.md)
- [MLOps Design](./008-mlops-design.md)
- [Data Ingestion](./011-data-ingestion.md)
- [Evaluation Metrics](./012-evaluation-metrics.md)

### External Resources
- [ZenML Documentation](https://docs.zenml.io/)
- [Scikit-learn Pipeline](https://scikit-learn.org/stable/modules/compose.html)

---

**Document Status**: Accepted  
**Last Reviewed**: 2026-10-31

# Training Pipeline Quick Start Guide

This guide will get you running the Student Performance Indicator training pipeline in under 5 minutes.

---

## 🚀 Quick Start (3 Steps)

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare Data

Place your dataset at:
```
artifacts/data/raw/dataset.csv
```

Or update `config/data_ingestion_config.yaml` with your data source.

### 3. Run Pipeline

**Fastest way (uses all defaults):**
```bash
python run_pipeline.py --quick
```

**That's it!** The pipeline will:
- ✅ Load and validate data
- ✅ Engineer features
- ✅ Train Linear Regression & KNN models
- ✅ Evaluate performance
- ✅ Save artifacts to `artifacts/`

---

## 📊 View Results

### Check Evaluation Metrics

```bash
cat artifacts/evaluation/linearregression_evaluation.json
```

Key metrics:
- `metrics.r2_score` - Variance explained (target: ≥ 0.60)
- `metrics.mean_absolute_error` - Average error in points (target: ≤ 5.0)
- `metrics.root_mean_squared_error` - Error sensitivity (target: ≤ 7.0)

### Check Predictions

```bash
head artifacts/evaluation/linearregression_predictions.csv
```

Columns: `true_value`, `predicted_value`, `residual`, `absolute_error`

### Check Training Results

```bash
cat artifacts/models/training_results.json
```

Shows performance of both LinearRegression and KNNRegression.

---

## 🔧 Advanced Usage

### Custom Configuration

```bash
# Train with custom model parameters
python run_pipeline.py --model-training config/custom_training.yaml

# Use different data source
python run_pipeline.py --data-ingestion config/custom_ingestion.yaml
```

### Enable ZenML Tracking

```bash
# First time setup
zenml init
zenml up

# Run with tracking
python run_pipeline.py --enable-ui
```

Open browser to `http://localhost:8237` to view dashboard.

---

## 📁 Output Structure

After running, you'll have:

```
artifacts/
├── data/
│   ├── processed/              # Versioned datasets
│   └── features/               # Processed features (.npy files)
├── models/
│   ├── *_model.dill           # Trained models
│   └── training_results.json  # All model metrics
├── evaluation/
│   ├── *_evaluation.json      # Detailed metrics
│   └── *_predictions.csv      # True vs predicted
└── reports/
    └── validation/            # Data validation reports
```

---

## ❓ Common Issues

### Issue: Config file not found
```
Solution: Verify you're running from project root directory
```

### Issue: Dataset not found
```
Solution: Place dataset at artifacts/data/raw/dataset.csv
Or update config/data_ingestion_config.yaml with correct path
```

### Issue: Import errors
```
Solution: Ensure all dependencies installed: pip install -r requirements.txt
```

---

## 📚 Full Documentation

For complete pipeline documentation, see:
- [Training Pipeline Guide](docs/013-training-pipeline.md)
- [Evaluation Metrics](docs/012-evaluation-metrics.md)
- [MLOps Design](docs/008-mlops-design.md)

---

## 🎯 Next Steps

1. ✅ Review evaluation metrics
2. ✅ Analyze predictions CSV
3. ✅ Tune hyperparameters in config files
4. ✅ Experiment with different models
5. ✅ Deploy best model (coming soon)

**Happy Training!** 🎓

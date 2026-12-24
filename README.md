# Student Performance Indicator

An end-to-end machine learning project for predicting a student's `Exam_Score` from demographic, educational, behavioral, and resource-related information.

The project explores the factors associated with academic performance, prepares the data through a reproducible pipeline, trains and compares regression models, and supports future deployment as an early-intervention decision-support system.

> This is a demonstration project. Model predictions should support, not replace, the judgment of educators and must not be used as the sole basis for academic decisions.

## Problem Statement

Educational institutions often need to identify students who may require academic support before final assessments. This project builds a supervised regression system that estimates exam performance so educators can prioritize timely interventions, planning, and resources.

The demo is intentionally being developed in phases. The current implementation covers data ingestion, cleaning, validation, feature engineering, model training, and experiment tracking.

### Objective

- Predict `Exam_Score` from available student features.
- Identify potentially at-risk students before final results.
- Support data-driven, equitable allocation of educational resources.
- Preserve a reproducible and maintainable ML workflow.

## Dataset

The dataset contains **6,607 records**, **20 columns**, and 0 duplicate rows:

- 6 numeric columns
- 13 categorical columns
- 1 target variable: `Exam_Score`

The configured raw input is [dataset1.csv](artifacts/data/raw/dataset1.csv). It includes student study habits, attendance, prior scores, tutoring, sleep, physical activity, family and school context, parental involvement, resources, motivation, and peer influence.

## Architecture

The project follows a modular, configuration-driven machine learning workflow with CRISP-DM phases:

```text
Raw Data
  -> Data Ingestion
  -> Data Cleaning
  -> Data Validation
  -> Feature Engineering
  -> Model Training
  -> Model Evaluation
  -> MLflow / ZenML Experiment Tracking
  -> Saved Model and Reports
```

## Current Implementation

The active training configuration uses:

- Robust scaling for numeric predictors
- Ordinal, nominal, and binary encodings for categorical predictors
- Missingness indicators for three categorical columns
- 5-fold cross-validation
- MAE, RMSE, MSE, and R² tracking
- ZenML orchestration
- MLflow experiment tracking and model registry

## Technology Stack

- Python 3.13
- pandas and NumPy
- scikit-learn
- Matplotlib and seaborn
- ZenML
- MLflow
- pytest
- Ruff, Black, mypy, Bandit, and pip-audit

## Getting Started

### Prerequisites

- Python 3.13
- Git
- pip

### Installation

```bash
git clone https://github.com/adamu-joseph/student-performance-indicator.git
cd student-performance-indicator

python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

```bash
# macOS/Linux
source .venv/bin/activate
```

Install the project dependencies:

For the pinned local environment:

```bash
pip install -r requirements.txt
```

### Run the Training Pipeline

From the repository root:

```bash
python -m student_perform.run_pipeline
```

Pipeline configuration is controlled by the YAML files in [config](config/). The default dataset source is [dataset1.csv](artifacts/data/raw/dataset1.csv).

Generated reports and artifacts are stored in [artifacts](artifacts/).

### Run Prediction Inference with Docker

The inference image contains only the API, prediction code, fitted model artifacts,
and runtime dependencies; it does not install or package the training pipeline.
Github Actions builds the image and pushes it to docker hub.

## Documentation

- [Problem Definition](docs/001-problem-definition.md)
- [Architecture](docs/000-architecture.md)
- [Project Structure](docs/002-project-structure.md)
- [Developer Guide](docs/developer-guide.md)
- [EDA Report](artifacts/reports/eda_report.md)
- [MLOps Design](docs/008-mlops-design.md)

## Ethical and Responsible Use

Student data is sensitive. This project should:

- Use only authorized and appropriately governed data.
- Limit access and retain only necessary information.
- Monitor performance across demographic and school cohorts.
- Avoid discriminatory or automatic high-stakes decisions.
- Keep predictions understandable and provide human review.
- Clearly communicate uncertainty to educators and students.

## License

MIT License

Copyright (c) 2026 Joseph Ohigwere Adamu (Codex)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Acknowledgements

- [Krish Naik](https://youtu.be/Rv6UFGNmNZg)
- [Students Performance in Exams dataset](https://www.kaggle.com/datasets/spscientist/students-performance-in-exams?datasetID=74977)
- Inspired by [Israel Adegoke](https://www.linkedin.com/in/israeladegoke-aidol/)

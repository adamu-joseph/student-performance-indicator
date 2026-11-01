# Model Evaluation Metrics

Status: Accepted

**Last Updated:** 2026-10-31  
**Maintainer:** Adamu Joseph Ohigwere

---

## Overview

This document defines the three primary evaluation metrics used to assess the performance of the Student Performance Indicator regression models. These metrics provide complementary perspectives on model quality: explained variance, average error magnitude, and error sensitivity.

The metrics align with the project's business objective: predicting student exam scores accurately enough to enable early intervention for at-risk students.

---

## Selected Metrics

### 1. R² Score (Coefficient of Determination)

#### Definition

R² (R-squared) measures the proportion of variance in the target variable that is explained by the model's predictions. It compares the model's performance against a naive baseline that always predicts the mean value.

#### Range

- **1.0**: Perfect predictions (all variance explained)
- **0.0**: Model performs no better than predicting the mean
- **< 0.0**: Model performs worse than the mean baseline

#### Interpretation

- **R² = 0.85**: The model explains 85% of the variance in exam scores
- **R² = 0.60**: 60% of score variance is captured by the model
- **R² = 0.40**: Poor fit; significant variance remains unexplained

#### Why We Use It

- **Interpretability**: Directly answers "How much variance does the model explain?"
- **Baseline comparison**: Quantifies improvement over naive mean prediction
- **Standardized**: Comparable across different datasets and scales
- **Business relevance**: Higher R² means more reliable predictions for intervention decisions

#### Project Threshold

- **Minimum acceptable R²**: 0.60 (60% variance explained)
- **Target R²**: ≥ 0.75 for production deployment

---

### 2. MAE (Mean Absolute Error)

#### Definition

MAE measures the average absolute difference between predicted and true values. It represents the typical prediction error magnitude in the original units (exam score points).

#### Range

- **0.0**: Perfect predictions (no error)
- **> 0.0**: Higher values indicate larger average errors

#### Interpretation

- **MAE = 2.5**: On average, predictions are off by 2.5 exam points
- **MAE = 5.0**: Average error is 5 points per prediction
- **MAE = 10.0**: Predictions typically deviate by 10 points (poor performance)

#### Why We Use It

- **Intuitive**: Error is expressed in the same units as the target (exam scores)
- **Robust**: Less sensitive to outliers than MSE/RMSE
- **Actionable**: Educators can directly interpret "average error of X points"
- **Linear penalty**: All errors weighted equally (unlike squared errors)

#### Project Threshold

- **Maximum acceptable MAE**: 5.0 points
- **Target MAE**: ≤ 3.0 points for high-confidence predictions

#### Use Case Example

If MAE = 4.0 on a test set with exam scores ranging from 55 to 101:
- Predictions are typically within ±4 points of the true score
- For a student predicted to score 70, actual score likely falls between 66-74
- Acceptable for early intervention flagging (e.g., identifying students below 65)

---

### 3. RMSE (Root Mean Squared Error)

#### Definition

RMSE measures the square root of the average squared differences between predictions and true values. It penalizes larger errors more heavily than MAE due to the squaring operation.

#### Range

- **0.0**: Perfect predictions
- **> 0.0**: Higher values indicate larger errors

#### Interpretation

- **RMSE = 3.0**: Typical prediction error is ~3 points, with emphasis on larger errors
- **RMSE = 7.0**: Moderate error with some significant mispredictions
- **RMSE = 12.0**: Large systematic or frequent errors

#### Why We Use It

- **Outlier sensitivity**: Heavily penalizes large prediction errors
- **Optimization target**: Squared loss is commonly used in model training
- **Statistical properties**: Related to standard deviation of residuals
- **Complementary to MAE**: RMSE > MAE indicates presence of outliers

#### Project Threshold

- **Maximum acceptable RMSE**: 7.0 points
- **Target RMSE**: ≤ 5.0 points

#### Relationship to MAE

The gap between RMSE and MAE reveals error distribution characteristics:

- **RMSE ≈ MAE**: Errors are consistent and normally distributed
- **RMSE >> MAE**: Presence of outliers or occasional large errors
- **Example**: MAE = 3.5, RMSE = 6.0 → model has some large mispredictions

---

## Metric Comparison

| Metric | Unit | Robust to Outliers | Interpretability | Primary Use |
|--------|------|-------------------|------------------|-------------|
| **R²** | None (0-1) | Moderate | High | Overall model fit |
| **MAE** | Exam points | High | Very High | Average error magnitude |
| **RMSE** | Exam points | Low | High | Penalize large errors |

---

## Evaluation Strategy

### Primary Metric

**R² Score** is the primary metric for model selection because it:
- Directly measures explanatory power
- Allows comparison between different model types
- Aligns with business goal (maximize predictive accuracy)

### Supporting Metrics

**MAE and RMSE** provide complementary error magnitude information:
- MAE gives the typical error students/educators will encounter
- RMSE ensures the model doesn't make catastrophic mispredictions
- Together they reveal error distribution characteristics

### Combined Decision Rule

A model is acceptable for production if **all** thresholds are met:
1. R² ≥ 0.60 (explains at least 60% of variance)
2. MAE ≤ 5.0 (average error within 5 points)
3. RMSE ≤ 7.0 (no systematic large errors)

---

## Segment Analysis

In addition to overall metrics, evaluation includes performance across score ranges:

- **Low (55-65)**: At-risk students requiring intervention
- **Medium (65-75)**: Average performers
- **High (75-101)**: High achievers

**Why segment analysis matters:**
- Target distribution is concentrated around 67 (skewness 1.64, kurtosis 10.58)
- Aggregate metrics may mask poor performance at distribution tails
- Early intervention requires accurate detection of low-scoring students

Each segment reports R², MAE, and RMSE separately to ensure the model performs well across the full score range.

---

## Residual Analysis

Beyond the three core metrics, evaluation includes:

### Residual Statistics
- Mean (should be near 0 for unbiased predictions)
- Standard deviation (spread of errors)
- Median, Q25, Q75 (error distribution shape)

### Outlier Detection
- Residuals beyond 3 standard deviations
- Count and percentage of outliers
- Identifies predictions requiring manual review

### Business Impact
- Residuals inform confidence intervals for predictions
- Large residuals flag students where model may be unreliable
- Enables human-in-the-loop verification for edge cases

---

## Implementation

### Configuration

Metrics and thresholds are defined in `config/model_evaluation_config.yaml`:

```yaml
metrics:
  - r2_score
  - mean_absolute_error
  - root_mean_squared_error

thresholds:
  min_r2_score: 0.60
  max_mae: 5.0
  max_rmse: 7.0
```

### Component

Evaluation logic is implemented in `src/components/model_evaluation.py`:
- `compute_metrics()`: Calculate R², MAE, RMSE
- `analyze_residuals()`: Residual diagnostics and outliers
- `segment_analysis()`: Performance across score ranges
- `check_thresholds()`: Validate against acceptance criteria

### Pipeline Integration

Evaluation runs after model training via `model_evaluation_step`:

```python
evaluation_report, predictions, passed = model_evaluation_step(
    model_path=best_model_path,
    x_test_path=x_test,
    y_test_path=y_test,
    model_name=best_model_name,
)
```

---

## References

### Internal Documents
- [Problem Definition](./001-problem-definition.md) - Success metrics definition
- [EDA Report](./adr/eda_report.md) - Data distribution and modeling implications

### External Resources
- [Scikit-learn Metrics Documentation](https://scikit-learn.org/stable/modules/model_evaluation.html)
- [Regression Metrics Explained (Towards Data Science)](https://towardsdatascience.com/metrics-to-evaluate-your-machine-learning-algorithm-f10ba6e38234)

---

## Decision Rationale

### Why These Three Metrics?

1. **Completeness**: R² (fit), MAE (average error), RMSE (large errors) provide comprehensive coverage
2. **Complementary**: Each reveals different aspects of model performance
3. **Standard practice**: Industry-standard metrics for regression problems
4. **Interpretability**: All three are easily explained to non-technical stakeholders
5. **Actionable**: Clear thresholds enable go/no-go deployment decisions

### Why Not Other Metrics?

- **MAPE (Mean Absolute Percentage Error)**: Not suitable when target values can be near zero
- **Explained Variance Score**: Highly correlated with R²; redundant
- **Median Absolute Error**: Covered by residual analysis quartiles
- **Max Error**: Too sensitive to single outliers for production acceptance

---

## Future Enhancements

Potential additions for v2.0:
- Confidence intervals for predictions
- Calibration analysis (predicted vs actual score distributions)
- Fairness metrics across demographic groups
- Per-feature contribution to prediction errors

---

**Document Status**: Accepted  
**Approved By**: Project Lead  
**Date**: 2026-10-31

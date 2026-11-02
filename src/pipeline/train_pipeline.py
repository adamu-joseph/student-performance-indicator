"""End-to-end training pipeline for student performance prediction.

This pipeline orchestrates the complete ML workflow from data ingestion
to model evaluation, producing a trained model ready for deployment.
"""

from __future__ import annotations

from pathlib import Path

from zenml import pipeline

from steps import *
from utils.logger import get_logger

logger = get_logger()

@pipeline(enable_cache=True)
def train_pipeline(
    data_ingestion_config_path: str | Path | None = None,
    data_validation_config: str | Path | None = None,
    feature_engineering_config: str | Path | None = None,
    model_training_config: str | Path | None = None,
    model_evaluation_config: str | Path | None = None,
) -> None:
    """Complete end-to-end training pipeline for student performance prediction.

    This pipeline executes the following steps in sequence:
    - Acquires Data Ingesgion configuration
    - Data Ingestion - Acquire and version the dataset
    2. Data Validation - Validate schema, quality, and constraints
    3. Feature Engineering - Transform raw features into model-ready arrays
    4. Model Training - Train multiple models and select the best performer
    5. Model Evaluation - Evaluate performance with comprehensive metrics

    The pipeline produces:
    - Versioned dataset with manifest
    - Validation report
    - Processed feature arrays (train/test)
    - Fitted preprocessor
    - Trained model
    - Training results (all models)
    - Evaluation report with metrics
    - Predictions CSV

    Args:
        data_ingestion_config: Path to data ingestion YAML config (optional).
        data_validation_config: Path to data validation YAML config (optional).
        feature_engineering_config: Path to feature engineering YAML config (optional).
        model_training_config: Path to model training YAML config (optional).
        model_evaluation_config: Path to model evaluation YAML config (optional).

    Returns:
        None. Artifacts are automatically tracked by ZenML.
    """

    #============= Whole data ingestion Step ============
    
    logger.info("Starting training pipeline execution")

    # Step 1: Data Ingestion Configuration
    logger.info("Pipeline Step 1: Data Ingestion Configuration")
    
    config = data_ingestion_config_step(config_path=data_ingestion_config_path)
    
    # Step 2: Data Acquisition
    logger.info("Pipeline Step 2: Data Ingestion Acquisition")
    ingestion_object, raw_data = data_acquisition_step(config=config)

    # Step 3: Data Cleaning and Labeling
    logger.info("Pipeline Step 3: Data Cleaning and Labeling")
    cleaned_data, shape = data_cleaning_step(ingestion_object=ingestion_object, raw_data=raw_data)

    # Step 4: Collect Metadata
    logger.info("Pipeline Step 4: Collecting Metadata")
    metadata = collect_metadata_step(ingestion_object=ingestion_object)

    logger.info("Pipeline Step 2: Data Ingestion")
    if config:
        validation_report = data_validation_step(
            dataset_path=dataset_path, config_path=data_validation_config
        )
    else:
        validation_report = data_validation_step(dataset_path=dataset_path)

    # Step 3: Feature Engineering
    logger.info("Pipeline Step 3/5: Feature Engineering")
    if feature_engineering_config:
        (
            x_train_path,
            x_test_path,
            y_train_path,
            y_test_path,
            preprocessor_path,
        ) = feature_engineering_step(
            dataset_path=dataset_path, config_path=feature_engineering_config
        )
    else:
        (
            x_train_path,
            x_test_path,
            y_train_path,
            y_test_path,
            preprocessor_path,
        ) = feature_engineering_step(dataset_path=dataset_path)

    # Step 4: Model Training
    logger.info("Pipeline Step 4/5: Model Training")
    if model_training_config:
        best_model_path, best_model_name, training_results_path = model_training_step(
            x_train_path=x_train_path,
            x_test_path=x_test_path,
            y_train_path=y_train_path,
            y_test_path=y_test_path,
            config_path=model_training_config,
        )
    else:
        best_model_path, best_model_name, training_results_path = model_training_step(
            x_train_path=x_train_path,
            x_test_path=x_test_path,
            y_train_path=y_train_path,
            y_test_path=y_test_path,
        )

    # Step 5: Model Evaluation
    logger.info("Pipeline Step 5/5: Model Evaluation")
    if model_evaluation_config:
        (
            evaluation_report_path,
            predictions_path,
            thresholds_passed,
        ) = model_evaluation_step(
            model_path=best_model_path,
            x_test_path=x_test_path,
            y_test_path=y_test_path,
            model_name=best_model_name,
            config_path=model_evaluation_config,
        )
    else:
        (
            evaluation_report_path,
            predictions_path,
            thresholds_passed,
        ) = model_evaluation_step(
            model_path=best_model_path,
            x_test_path=x_test_path,
            y_test_path=y_test_path,
            model_name=best_model_name,
        )

    logger.info(
        "Training pipeline completed",
        best_model=best_model_name,
        thresholds_passed=thresholds_passed,
        model_path=str(best_model_path),
        evaluation_report=str(evaluation_report_path),
    )


@pipeline(enable_cache=True)
def quick_train_pipeline() -> None:
    """Lightweight training pipeline using default configurations.

    This is a simplified version of the full training pipeline that uses
    all default configuration files. Ideal for quick experiments and
    development iteration.

    Executes:
    1. Data Ingestion (default config)
    2. Data Validation (default config)
    3. Feature Engineering (default config)
    4. Model Training (default config)
    5. Model Evaluation (default config)

    Returns:
        None. Artifacts are automatically tracked by ZenML.
    """

    logger.info("Starting quick training pipeline with default configs")

    # Execute all steps with default configurations
    dataset_path = data_ingestion_step()
    validation_report = data_validation_step(dataset_path=dataset_path)
    (
        x_train_path,
        x_test_path,
        y_train_path,
        y_test_path,
        preprocessor_path,
    ) = feature_engineering_step(dataset_path=dataset_path)

    best_model_path, best_model_name, training_results_path = model_training_step(
        x_train_path=x_train_path,
        x_test_path=x_test_path,
        y_train_path=y_train_path,
        y_test_path=y_test_path,
    )

    (
        evaluation_report_path,
        predictions_path,
        thresholds_passed,
    ) = model_evaluation_step(
        model_path=best_model_path,
        x_test_path=x_test_path,
        y_test_path=y_test_path,
        model_name=best_model_name,
    )

    logger.info(
        "Quick training pipeline completed",
        best_model=best_model_name,
        thresholds_passed=thresholds_passed,
    )


__all__ = ["train_pipeline", "quick_train_pipeline"]

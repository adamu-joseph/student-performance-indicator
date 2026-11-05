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
    data_cleaning_config: str | Path | None = None,
    feature_engineering_config: str | Path | None = None,
    model_training_config: str | Path | None = None,
    model_evaluation_config: str | Path | None = None,
) -> None:
    """Complete end-to-end training pipeline for student performance prediction.

    This pipeline executes the following steps in sequence:
    1. Data Ingestion - Acquire and version the dataset
    2. Data Validation - Validate schema, quality, and constraints
    3. Data Cleaning - Handle missing values, duplicates, and outliers
    4. Feature Engineering - Transform raw features into model-ready arrays
    5. Model Training - Train multiple models and select the best performer
    6. Model Evaluation - Evaluate performance with comprehensive metrics

    The pipeline produces:
    - Versioned dataset with manifest
    - Validation report
    - Cleaned dataset
    - Cleaning report
    - Processed feature arrays (train/test)
    - Fitted preprocessor
    - Trained model
    - Training results (all models)
    - Evaluation report with metrics
    - Predictions CSV

    Args:
        data_ingestion_config: Path to data ingestion YAML config (optional).
        data_validation_config: Path to data validation YAML config (optional).
        data_cleaning_config: Path to data cleaning YAML config (optional).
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

    # Step 3: Collect Metadata
    logger.info("Pipeline Step 3: Collecting Metadata")
    metadata = collect_metadata_step(ingestion_object=ingestion_object)

    #============= Data Validation Step ============

    logger.info("Pipeline Step 4: Data Validation")

    # Step 4.1: Data Validation Configuration
    logger.info("Pipeline Step 4.1: Loading Validation Configuration")
    validation_config = data_validation_config_step(config_path=data_validation_config)

    # Step 4.2: Data Validation Checks
    logger.info("Pipeline Step 4.2: Running Validation Checks")
    output_dir, validation_report = data_validation_check_step(
        config=validation_config, data=raw_data
    )

    # Step 4.3: Save Validation Report (optional JSON export)
    logger.info("Pipeline Step 4.3: Saving Validation Report to JSON")
    validation_report_path = save_validation_report_step(
        validation_report=validation_report,
        output_dir=output_dir
    )

    #============= Data Cleaning Step ============

    logger.info("Pipeline Step 5: Data Cleaning")

    # Step 5.1: Data Cleaning Configuration
    logger.info("Pipeline Step 5.1: Loading Cleaning Configuration")
    if data_cleaning_config:
        cleaning_config = data_cleaning_config_step(config_path=data_cleaning_config)
    else:
        cleaning_config = data_cleaning_config_step()

    # Step 5.2: Data Cleaning Operations
    logger.info("Pipeline Step 5.2: Running Cleaning Operations")
    cleaned_data, cleaning_report = data_cleaning_step(
        config=cleaning_config, data=raw_data
    )

    # Step 5.3: Save Cleaning Report (optional JSON export)
    logger.info("Pipeline Step 5.3: Saving Cleaning Report to JSON")
    cleaning_report_path = save_cleaning_report_step(
        cleaning_report=cleaning_report
    )

    #============= Feature Engineering Step ============

    logger.info("Pipeline Step 6: Feature Engineering")

    # Step 6.1: Feature Engineering Configuration
    logger.info("Pipeline Step 6.1: Loading Feature Engineering Configuration")
    if feature_engineering_config:
        fe_config = feature_engineering_config_step(config_path=feature_engineering_config)
    else:
        fe_config = feature_engineering_config_step()

    # Step 6.2: Feature Transformation
    logger.info("Pipeline Step 6.2: Transforming Features")
    x_train, x_test, y_train, y_test, preprocessor = feature_engineering_step(
        data=cleaned_data, config=fe_config
    )

    #============= Model Training Step ============

    logger.info("Pipeline Step 7: Model Training")

    # Step 7.1: Load model training configuration
    logger.info("Pipeline Step 7.1: Loading Model Training Configuration")
    if model_training_config:
        training_config = model_training_config_step(config_path=model_training_config)
    else:
        training_config = model_training_config_step()

    # Step 7.2: Train models and select best
    logger.info("Pipeline Step 7.2: Training Models and Selecting Best")
    best_model, best_model_name, training_results = model_training_step(
        x_train=x_train,
        x_test=x_test,
        y_train=y_train,
        y_test=y_test,
        config=training_config,
    )

    # Step 7.3: Save training report (optional JSON export)
    logger.info("Pipeline Step 7.3: Saving Training Report to JSON")
    training_report_path = save_training_report_step(
        training_results=training_results,
        best_model_name=best_model_name,
    )

    #============= Model Evaluation Step ============

    logger.info("Pipeline Step 8: Model Evaluation")

    # Step 8.1: Load model evaluation configuration
    logger.info("Pipeline Step 8.1: Loading Model Evaluation Configuration")
    if model_evaluation_config:
        evaluation_config = model_evaluation_config_step(
            config_path=model_evaluation_config
        )
    else:
        evaluation_config = model_evaluation_config_step()  # Default config

    # Step 8.2: Evaluate model performance
    logger.info("Pipeline Step 8.2: Evaluating Model Performance")
    evaluation_results, predictions, thresholds_passed = model_evaluation_step(
        model=best_model,        # Model artifact from training step
        x_test=x_test,           # Array artifact from feature engineering
        y_test=y_test,           # Array artifact from feature engineering
        model_name=best_model_name,
        config=evaluation_config,
    )

    # Step 8.3: Save evaluation report and predictions (optional JSON/CSV export)
    logger.info("Pipeline Step 8.3: Saving Evaluation Report and Predictions")
    evaluation_report_path, predictions_path = save_evaluation_report_step(
        evaluation_results=evaluation_results,
        predictions=predictions,
        y_test=y_test,
        model_name=best_model_name,
        config=evaluation_config,
    )

    logger.info(
        "Training pipeline completed successfully",
        best_model=best_model_name,
        thresholds_passed=thresholds_passed,
        x_train_shape=x_train.shape,
        x_test_shape=x_test.shape,
    )



# TODO: Refactor quick_train_pipeline after all steps are refactored
# @pipeline(enable_cache=True)
# def quick_train_pipeline() -> None:
#     """Lightweight training pipeline using default configurations.
#
#     This is a simplified version of the full training pipeline that uses
#     all default configuration files. Ideal for quick experiments and
#     development iteration.
#
#     Executes:
#     1. Data Ingestion (default config)
#     2. Data Validation (default config)
#     3. Feature Engineering (default config)
#     4. Model Training (default config)
#     5. Model Evaluation (default config)
#
#     Returns:
#         None. Artifacts are automatically tracked by ZenML.
#     """
#     # Will be re-enabled after model training and evaluation refactoring
#     pass


__all__ = ["train_pipeline"]  # quick_train_pipeline temporarily disabled pending refactoring

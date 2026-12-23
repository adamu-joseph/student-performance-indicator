"""End-to-end training pipeline for student performance prediction.

This pipeline orchestrates the complete ML workflow from data ingestion
to model evaluation, producing a trained model ready for deployment.
"""

from pathlib import Path

from zenml import pipeline

from student_perform.steps import (
    collect_metadata_step,
    data_acquisition_step,
    data_cleaning_config_step,
    data_cleaning_step,
    data_ingestion_config_step,
    data_validation_check_step,
    data_validation_config_step,
    feature_engineering_config_step,
    feature_engineering_step,
    model_training_config_step,
    model_training_step,
    save_cleaning_report_step,
    save_model_artifacts_step,
    save_training_report_step,
    save_validation_report_step,
)
from student_perform.utils.logger import get_logger

logger = get_logger()


@pipeline(enable_cache=False)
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
    2. Data Cleaning - Handle missing values, duplicates, and outliers
    3. Data Validation - Validate schema, quality, and constraints
    4. Feature Engineering - Transform raw features into model-ready arrays
    5. Model Training - Train multiple models and select the best performer
    6. Model Evaluation - Evaluate performance with comprehensive metrics

    The pipeline produces:
    - Versioned dataset with manifest
    - Cleaned dataset
    - Cleaning report
    - Validation report
    - Processed feature arrays (train/test)
    - Fitted preprocessor
    - Trained model
    - Training results (all models)
    - Evaluation report with metrics
    - Predictions CSV

    Args:
        data_ingestion_config: Path to data ingestion YAML config (optional).
        data_cleaning_config: Path to data cleaning YAML config (optional).
        data_validation_config: Path to data validation YAML config (optional).
        feature_engineering_config: Path to feature engineering YAML config (optional).
        model_training_config: Path to model training YAML config (optional).
        model_evaluation_config: Path to model evaluation YAML config (optional).

    Returns:
        None. Artifacts are automatically tracked by ZenML.
    """

    # ============= Whole data ingestion Step ============

    logger.info("Starting training pipeline execution")

    # Step 1: Data Ingestion Configuration
    logger.info("Registering Pipeline Step 1: Data Ingestion Configuration")

    config = data_ingestion_config_step(config_path=data_ingestion_config_path)

    # Step 2: Data Acquisition
    logger.info("Registering Pipeline Step 2: Data Ingestion Acquisition")
    ingestion_object, raw_data = data_acquisition_step(config=config)

    # Step 3: Collect Metadata
    logger.info("Registering Pipeline Step 3: Collecting Metadata")
    _ = collect_metadata_step(ingestion_object=ingestion_object)

    # ============= Data Validation Step ============

    logger.info("Registering Pipeline Step 4: Data Cleaning")

    # Step 4.1: Data Cleaning Configuration
    logger.info("Registering Pipeline Step 4.1: Loading Cleaning Configuration")
    if data_cleaning_config:
        cleaning_config = data_cleaning_config_step(config_path=data_cleaning_config)
    else:
        cleaning_config = data_cleaning_config_step()

    # Step 4.2: Data Cleaning Operations
    logger.info("Registering Pipeline Step 4.2: Running Cleaning Operations")
    cleaned_data, cleaning_report = data_cleaning_step(
        config=cleaning_config, data=raw_data
    )

    # Step 4.3: Save Cleaning Report (optional JSON export)
    logger.info("Registering Pipeline Step 4.3: Saving Cleaning Report to JSON")
    _ = save_cleaning_report_step(cleaning_report=cleaning_report)

    # ============= Data Cleaning Step ============

    logger.info("Registering Pipeline Step 5: Data Validation")

    # Step 5.1: Data Validation Configuration
    logger.info("Registering Pipeline Step 5.1: Loading Validation Configuration")
    validation_config = data_validation_config_step(config_path=data_validation_config)

    # Step 5.2: Data Validation Checks
    logger.info("Registering Pipeline Step 5.2: Running Validation Checks")
    output_dir, validation_report = data_validation_check_step(
        config=validation_config, data=raw_data
    )

    # Step 5.3: Save Validation Report (optional JSON export)
    logger.info("Registering Pipeline Step 5.3: Saving Validation Report to JSON")
    _ = save_validation_report_step(
        validation_report=validation_report, output_dir=output_dir
    )

    # ============= Feature Engineering Step ============

    logger.info("Registering Pipeline Step 6: Feature Engineering")

    # Step 6.1: Feature Engineering Configuration
    logger.info(
        "Registering Pipeline Step 6.1: Loading Feature Engineering Configuration"
    )
    if feature_engineering_config:
        fe_config = feature_engineering_config_step(
            config_path=feature_engineering_config
        )
    else:
        fe_config = feature_engineering_config_step()

    # Step 6.2: Feature Transformation
    logger.info("Registering Pipeline Step 6.2: Transforming Features")
    feature_names, x_train, x_test, y_train, y_test, preprocessor = (
        feature_engineering_step(data=cleaned_data, config=fe_config)
    )

    # ============= Model Training Step ============

    logger.info("Registering Pipeline Step 7: Model Training")

    # Step 7.1: Load model training configuration
    logger.info("Registering Pipeline Step 7.1: Loading Model Training Configuration")
    if model_training_config:
        training_config = model_training_config_step(config_path=model_training_config)
    else:
        training_config = model_training_config_step()

    # Step 7.2: Train models and select best
    logger.info("Registering Pipeline Step 7.2: Training Models and Selecting Best")
    best_model, best_model_name, training_results = model_training_step(
        x_train=x_train,
        x_test=x_test,
        y_train=y_train,
        y_test=y_test,
        config=training_config,
    )

    logger.info("Registering Pipeline Step 7.3: Saving Model Artifacts")
    _ = save_model_artifacts_step(
        feature_names=feature_names,
        x_train=x_train,
        x_test=x_test,
        y_train=y_train,
        y_test=y_test,
        model=best_model,
        preprocessor=preprocessor,
    )

    # Step 7.4: Save training report (optional JSON export)
    logger.info("Registering Pipeline Step 7.4: Saving Training Report to JSON")
    _ = save_training_report_step(
        training_results=training_results,
        best_model_name=best_model_name,
    )

    # # ============= Model Evaluation Step ============

    # logger.info("Registering Pipeline Step 8: Model Evaluation")

    # # Step 8.1: Load model evaluation configuration
    # logger.info("Registering Pipeline Step 8.1: Loading Model Evaluation Configuration")
    # if model_evaluation_config:
    #     evaluation_config = model_evaluation_config_step(
    #         config_path=model_evaluation_config
    #     )
    # else:
    #     evaluation_config = model_evaluation_config_step()  # Default config

    # # Step 8.2: Evaluate model performance
    # logger.info("Registering Pipeline Step 8.2: Evaluating Model Performance")
    # evaluation_results, predictions, thresholds_passed = model_evaluation_step(
    #     model=best_model,  # Model artifact from training step
    #     x_test=x_test,  # Array artifact from feature engineering
    #     y_test=y_test,  # Array artifact from feature engineering
    #     model_name=best_model_name,
    #     config=evaluation_config,
    # )

    # # Step 8.3: Save evaluation report and predictions (optional JSON/CSV export)
    # logger.info("Registering Pipeline Step 8.3: Saving Evaluation Report and Predictions")
    # evaluation_report_path, predictions_path = save_evaluation_report_step(
    #     evaluation_results=evaluation_results,
    #     predictions=predictions,
    #     y_test=y_test,
    #     model_name=best_model_name,
    #     config=evaluation_config,
    # )

    logger.info(
        "Training pipeline steps registered successfully",
    )


__all__ = ["train_pipeline"]

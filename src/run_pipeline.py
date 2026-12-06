"""Execute the complete student performance prediction training pipeline.

This script runs the end-to-end ML pipeline including:
- Data Ingestion
- Data Cleaning
- Data Validation
- Feature Engineering
- Model Training
- Model Evaluation
"""

from __future__ import annotations

from pathlib import Path

from pipeline import train_pipeline 

from utils.logger import get_logger

# Disable click.edit globally
import click
def _forbidden_edit(*args, **kwargs):
    raise RuntimeError("click.edit() is disabled for security reasons")
click.edit = _forbidden_edit

# Initialize logger
logger = get_logger()

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Configuration file paths
DATA_INGESTION_CONFIG = PROJECT_ROOT / "config" / "data_ingestion_config.yaml"
DATA_VALIDATION_CONFIG = PROJECT_ROOT / "config" / "data_validation_config.yaml"
DATA_CLEANING_CONFIG = PROJECT_ROOT / "config" / "data_cleaning_config.yaml"
FEATURE_ENGINEERING_CONFIG = PROJECT_ROOT / "config" / "feature_engineering_config.yaml"
MODEL_TRAINING_CONFIG = PROJECT_ROOT / "config" / "model_training_config.yaml"
MODEL_EVALUATION_CONFIG = PROJECT_ROOT / "config" / "model_evaluation_config.yaml"


def main() -> None:
    """Run the complete training pipeline with all configuration files."""
    logger.info("=" * 80)
    logger.info("Starting Student Performance Prediction Training Pipeline")
    logger.info("=" * 80)
    logger.info("Project Root: %s", PROJECT_ROOT)

    try:
        # Verify all config files exist
        logger.info("Verifying configuration files...")
        config_files = {
            "Data Ingestion": DATA_INGESTION_CONFIG,
            "Data Validation": DATA_VALIDATION_CONFIG,
            "Data Cleaning": DATA_CLEANING_CONFIG,
            "Feature Engineering": FEATURE_ENGINEERING_CONFIG,
            "Model Training": MODEL_TRAINING_CONFIG,
            "Model Evaluation": MODEL_EVALUATION_CONFIG,
        }

        for name, path in config_files.items():
            if path.exists():
                logger.info("✓ %s config found: %s", name, path.name)
            else:
                logger.warning(
                    "✗ %s config not found: %s (will use defaults)", name, path.name
                )

        logger.info("-" * 80)

        # Execute the training pipeline
        logger.info("Executing training pipeline...")
        train_pipeline(
            data_ingestion_config_path=str(DATA_INGESTION_CONFIG),
            data_validation_config=str(DATA_VALIDATION_CONFIG),
            data_cleaning_config=str(DATA_CLEANING_CONFIG),
            feature_engineering_config=str(FEATURE_ENGINEERING_CONFIG),
            model_training_config=str(MODEL_TRAINING_CONFIG),
            model_evaluation_config=str(MODEL_EVALUATION_CONFIG),
        )

        logger.info("=" * 80)
        logger.info("Training pipeline completed successfully!")
        logger.info("=" * 80)

    except FileNotFoundError as e:
        logger.exception("Configuration file not found: %s", str(e))
        logger.exception("Pipeline execution failed")
        raise
    except ValueError as e:
        logger.exception("Configuration or validation error: %s", str(e))
        logger.exception("Pipeline execution failed")
        raise
    except Exception as e:
        logger.exception("Unexpected error during pipeline execution: %s", str(e))
        logger.exception("Pipeline execution failed")
        raise


if __name__ == "__main__":
    main()

"""Pipeline execution script for training the student performance model.

This script provides a command-line interface to execute the training pipeline
with configurable options for each component.

Usage:
    # Run with default configurations
    python run_pipeline.py

    # Run quick pipeline (defaults only)
    python run_pipeline.py --quick

    # Run with custom configurations
    python run_pipeline.py --data-ingestion config/custom_ingestion.yaml

    # Enable ZenML UI tracking
    python run_pipeline.py --enable-ui
"""

from __future__ import annotations

import sys
from pathlib import Path

import click

# Add src to Python path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pipeline import quick_train_pipeline, train_pipeline
from utils.logger import get_logger

logger = get_logger()


@click.command()
@click.option(
    "--quick",
    is_flag=True,
    default=False,
    help="Run quick pipeline with all default configurations",
)
@click.option(
    "--data-ingestion",
    type=click.Path(exists=True),
    default=None,
    help="Path to data ingestion config YAML",
)
@click.option(
    "--data-validation",
    type=click.Path(exists=True),
    default=None,
    help="Path to data validation config YAML",
)
@click.option(
    "--feature-engineering",
    type=click.Path(exists=True),
    default=None,
    help="Path to feature engineering config YAML",
)
@click.option(
    "--model-training",
    type=click.Path(exists=True),
    default=None,
    help="Path to model training config YAML",
)
@click.option(
    "--model-evaluation",
    type=click.Path(exists=True),
    default=None,
    help="Path to model evaluation config YAML",
)
@click.option(
    "--enable-ui",
    is_flag=True,
    default=False,
    help="Enable ZenML dashboard UI tracking",
)
def main(
    quick: bool,
    data_ingestion: str | None,
    data_validation: str | None,
    feature_engineering: str | None,
    model_training: str | None,
    model_evaluation: str | None,
    enable_ui: bool,
) -> None:
    """Execute the student performance training pipeline.

    This script orchestrates the complete ML training workflow using ZenML.
    All steps are tracked and artifacts are versioned automatically.
    """

    logger.info("Pipeline execution started")

    try:
        if enable_ui:
            logger.info("ZenML UI tracking enabled - run 'zenml up' to view dashboard")

        if quick:
            logger.info("Running quick training pipeline with default configurations")
            quick_train_pipeline()
        else:
            logger.info("Running full training pipeline with custom configurations")
            train_pipeline(
                data_ingestion_config=data_ingestion,
                data_validation_config=data_validation,
                feature_engineering_config=feature_engineering,
                model_training_config=model_training,
                model_evaluation_config=model_evaluation,
            )

        logger.info("Pipeline execution completed successfully")
        click.echo("\n✅ Training pipeline completed successfully!")
        click.echo("\nNext steps:")
        click.echo("  1. Review artifacts in the artifacts/ directory")
        click.echo("  2. Check evaluation metrics in artifacts/evaluation/")
        click.echo("  3. View ZenML dashboard with: zenml up")
        click.echo("  4. Deploy the model using the prediction pipeline")

    except Exception as exc:
        logger.error("Pipeline execution failed", error=str(exc), exc_info=True)
        click.echo(f"\n❌ Pipeline failed: {exc}", err=True)
        sys.exit(1)


if __name__ == "__main__":
    main()

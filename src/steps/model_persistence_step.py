"""ZenML step for saving trained model artifacts to disk."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

import pandas as pd
from zenml import step

from utils.logger import get_logger
from utils.utils import save_object

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "artifacts"
logger = get_logger()


@step
def save_model_artifacts_step(
    feature_names: list[str],
    x_train: Any,
    x_test: Any,
    y_train: Any,
    y_test: Any,
    model: Any,
    preprocessor: Any,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> tuple[
    Annotated[Path | None, "processed_dataset_path"],
    Annotated[Path, "model_path"],
    Annotated[Path, "preprocessor_path"],
]:
    """Persist processed data, the fitted model, and preprocessor.

    Args:
        feature_names: Names corresponding to columns in the transformed features.
        x_train: Transformed training features.
        x_test: Transformed test features.
        y_train: Training targets.
        y_test: Test targets.
        model: Fitted model selected by the training step.
        preprocessor: Fitted preprocessing pipeline from feature engineering.
        output_dir: Directory in which to save both objects.

    Returns:
        Paths to the processed dataset (or None if feature names are unavailable),
        serialized model, and preprocessor.
    """
    output_path = Path(output_dir)
    model_path = output_path / "models" / "model.pkl"
    preprocessor_path = output_path / "models" / "preprocessor.pkl"
    processed_dataset_path: Path | None = None

    try:
        logger.info(
            "Saving trained model artifacts",
            output_dir=str(output_path),
            feature_count=len(feature_names),
        )

        if feature_names:
            x_train_df = pd.DataFrame(x_train, columns=feature_names)
            x_test_df = pd.DataFrame(x_test, columns=feature_names)
            x_train_df["Target"] = y_train
            x_test_df["Target"] = y_test
            processed_df = pd.concat([x_train_df, x_test_df], ignore_index=True)

            processed_dataset_path = (
                output_path / "data" / "processed" / "processed_dataset.xlsx"
            )
            processed_dataset_path.parent.mkdir(parents=True, exist_ok=True)
            processed_df.to_excel(processed_dataset_path, index=False)
            logger.info(
                "Processed dataset saved",
                dataset_path=str(processed_dataset_path),
                row_count=len(processed_df),
                column_count=len(processed_df.columns),
            )
        else:
            logger.warning(
                "Skipping processed dataset export because feature names are empty"
            )

        save_object(model_path, model)
        logger.info("Trained model saved", model_path=str(model_path))

        save_object(preprocessor_path, preprocessor)
        logger.info(
            "Preprocessor saved",
            preprocessor_path=str(preprocessor_path),
        )

        logger.info(
            "Model artifacts saved successfully",
            model_path=str(model_path),
            preprocessor_path=str(preprocessor_path),
            processed_dataset_path=(
                str(processed_dataset_path) if processed_dataset_path else None
            ),
        )
        return processed_dataset_path, model_path, preprocessor_path
    except Exception as exc:
        logger.error(
            "Failed to save model artifacts",
            output_dir=str(output_path),
            error=str(exc),
            exc_info=True,
        )
        raise


__all__ = ["save_model_artifacts_step"]

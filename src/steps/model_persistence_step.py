"""ZenML step for saving trained model artifacts to disk."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

from zenml import step

from utils.logger import get_logger
from utils.utils import save_object

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "model"
logger = get_logger()


@step
def save_model_artifacts_step(
    model: Any,
    preprocessor: Any,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> tuple[
    Annotated[Path, "model_path"],
    Annotated[Path, "preprocessor_path"],
]:
    """Persist the fitted model and preprocessor as joblib artifacts.

    Args:
        model: Fitted model selected by the training step.
        preprocessor: Fitted preprocessing pipeline from feature engineering.
        output_dir: Directory in which to save both objects.

    Returns:
        Paths to the serialized model and preprocessor.
    """
    output_path = Path(output_dir)
    model_path = output_path / "model.pkl"
    preprocessor_path = output_path / "preprocessor.pkl"

    logger.info("Saving trained model artifacts", output_dir=str(output_path))
    save_object(model_path, model)
    save_object(preprocessor_path, preprocessor)
    return model_path, preprocessor_path


__all__ = ["save_model_artifacts_step"]

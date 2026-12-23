"""Utility modules for the Student Performance Indicator project."""

from __future__ import annotations

from typing import Any

__all__ = ["get_logger", "save_object", "load_object"]


def __getattr__(name: str) -> Any:
    """Load utility exports lazily to avoid package import cycles."""
    if name == "get_logger":
        from student_perform.utils.logger import get_logger

        return get_logger

    if name in {"load_object", "save_object"}:
        from student_perform.utils.utils import load_object, save_object

        return {"load_object": load_object, "save_object": save_object}[name]

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

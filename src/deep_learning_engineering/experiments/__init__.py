"""Experiment configuration, orchestration, tracking, and reproducibility.

Exports are loaded lazily so the pure-Python configuration API does not require
PyTorch, tabular dependencies, or the optional MLflow package.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from deep_learning_engineering.experiments.config import ExperimentConfig
    from deep_learning_engineering.experiments.metadata import capture_experiment_metadata
    from deep_learning_engineering.experiments.mlflow import MLflowRun, MLflowTracker
    from deep_learning_engineering.experiments.runner import (
        ExperimentResult,
        run_tabular_classification_experiment,
    )


_LAZY_EXPORTS = {
    "ExperimentConfig": ("deep_learning_engineering.experiments.config", "ExperimentConfig"),
    "ExperimentResult": ("deep_learning_engineering.experiments.runner", "ExperimentResult"),
    "MLflowRun": ("deep_learning_engineering.experiments.mlflow", "MLflowRun"),
    "MLflowTracker": ("deep_learning_engineering.experiments.mlflow", "MLflowTracker"),
    "capture_experiment_metadata": (
        "deep_learning_engineering.experiments.metadata",
        "capture_experiment_metadata",
    ),
    "run_tabular_classification_experiment": (
        "deep_learning_engineering.experiments.runner",
        "run_tabular_classification_experiment",
    ),
}


def __getattr__(name: str) -> Any:
    """Load an experiment feature only when its public name is requested."""

    try:
        module_name, attribute_name = _LAZY_EXPORTS[name]
    except KeyError as error:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from error

    module = import_module(module_name)
    value = getattr(module, attribute_name)
    globals()[name] = value
    return value


__all__ = [
    "ExperimentConfig",
    "ExperimentResult",
    "MLflowRun",
    "MLflowTracker",
    "capture_experiment_metadata",
    "run_tabular_classification_experiment",
]

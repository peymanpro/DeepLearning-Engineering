"""Optional MLflow integration for experiment tracking."""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from deep_learning_engineering.training.engine import EpochRecord


class MLflowTracker:
    """Small adapter around MLflow's fluent tracking API.

    MLflow is imported lazily at construction time, so users of the package
    core do not need to install the tracking extra. The fluent API manages
    process-global active runs and is not thread-safe; do not share one tracker
    across concurrent training threads.
    """

    def __init__(
        self,
        *,
        experiment_name: str,
        tracking_uri: str | None = None,
    ) -> None:
        if not experiment_name.strip():
            raise ValueError("experiment_name must not be empty")
        try:
            import mlflow
        except ImportError as error:
            raise ImportError(
                "MLflowTracker requires the optional tracking extra; "
                "install deep-learning-engineering[tracking]."
            ) from error

        self._mlflow: Any = mlflow
        if tracking_uri is not None:
            self._mlflow.set_tracking_uri(tracking_uri)
        self._mlflow.set_experiment(experiment_name)

    def start_run(
        self,
        *,
        run_name: str | None = None,
        tags: Mapping[str, str] | None = None,
        nested: bool = False,
    ) -> MLflowRun:
        """Create a context-managed run; metrics and artifacts require entry."""

        if self._mlflow.active_run() is not None and not nested:
            raise RuntimeError(
                "an MLflow run is already active; use nested=True only when nesting is intentional"
            )
        return MLflowRun(self._mlflow, run_name=run_name, tags=tags, nested=nested)


class MLflowRun:
    """Context-managed MLflow run with typed helpers for this project's trainer."""

    def __init__(
        self,
        mlflow_module: Any,
        *,
        run_name: str | None,
        tags: Mapping[str, str] | None,
        nested: bool,
    ) -> None:
        self._mlflow = mlflow_module
        self._run_name = run_name
        self._tags = dict(tags or {})
        self._nested = nested
        self._entered = False

    def __enter__(self) -> MLflowRun:
        if self._entered:
            raise RuntimeError("an MLflowRun context cannot be entered more than once")
        self._mlflow.start_run(
            run_name=self._run_name,
            tags=self._tags or None,
            nested=self._nested,
        )
        self._entered = True
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> Literal[False]:
        if self._entered:
            self._mlflow.end_run(status="FAILED" if exc_type is not None else "FINISHED")
            self._entered = False
        return False

    def _ensure_active(self) -> None:
        if not self._entered or self._mlflow.active_run() is None:
            raise RuntimeError("enter the MLflowRun context before logging")

    def log_params(self, params: Mapping[str, object]) -> None:
        """Log scalar-like parameters after converting values to strings."""

        self._ensure_active()
        normalized: dict[str, str] = {}
        for key, value in params.items():
            if not key:
                raise ValueError("parameter names must not be empty")
            if isinstance(value, (dict, list, tuple, set)):
                raise TypeError(
                    f"parameter {key!r} is structured; log it as a JSON artifact instead"
                )
            normalized[key] = str(value)
        if normalized:
            self._mlflow.log_params(normalized)

    def log_metrics(self, metrics: Mapping[str, int | float], *, step: int) -> None:
        """Log finite scalar metrics at a non-negative training step."""

        self._ensure_active()
        if step < 0:
            raise ValueError("metric step must be non-negative")
        normalized: dict[str, float] = {}
        for key, value in metrics.items():
            numeric = float(value)
            if not key:
                raise ValueError("metric names must not be empty")
            if not math.isfinite(numeric):
                raise ValueError(f"metric {key!r} must be finite")
            normalized[key] = numeric
        if normalized:
            self._mlflow.log_metrics(normalized, step=step)

    def log_epoch(self, record: EpochRecord) -> None:
        """Log one Trainer epoch record; suitable as Trainer.on_epoch_end."""

        metrics = {
            "train/loss": record.train.loss,
            "validation/loss": record.validation.loss,
            "train/samples": record.train.samples,
            "validation/samples": record.validation.samples,
            "train/batches": record.train.batches,
            "validation/batches": record.validation.batches,
            "learning_rate": record.learning_rate,
        }
        if record.train.accuracy is not None:
            metrics["train/accuracy"] = record.train.accuracy
        if record.validation.accuracy is not None:
            metrics["validation/accuracy"] = record.validation.accuracy
        self.log_metrics(metrics, step=record.epoch)

    def log_dict(self, value: Mapping[str, Any], *, artifact_file: str) -> None:
        """Serialize structured run configuration or metadata as a JSON artifact."""

        self._ensure_active()
        if not artifact_file or Path(artifact_file).is_absolute():
            raise ValueError("artifact_file must be a non-empty run-relative path")
        if ".." in Path(artifact_file).parts:
            raise ValueError("artifact_file must not escape the run artifact directory")
        self._mlflow.log_dict(dict(value), artifact_file=artifact_file)

    def log_artifact(self, path: str | Path, *, artifact_path: str | None = None) -> None:
        """Log a local file or directory as a run artifact."""

        self._ensure_active()
        artifact = Path(path)
        if not artifact.exists():
            raise FileNotFoundError(f"artifact path does not exist: {artifact}")
        self._mlflow.log_artifact(str(artifact), artifact_path=artifact_path)

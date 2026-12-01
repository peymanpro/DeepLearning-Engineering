"""Reproducible tabular classification experiment orchestration."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor, nn
from torch.optim import Optimizer

from deep_learning_engineering.experiments.config import ExperimentConfig
from deep_learning_engineering.experiments.metadata import capture_experiment_metadata
from deep_learning_engineering.serving.artifacts import save_model_artifact
from deep_learning_engineering.training.engine import EpochMetrics, EpochRecord, Trainer
from deep_learning_engineering.utils.reproducibility import seed_everything

if TYPE_CHECKING:
    from deep_learning_engineering.data.tabular import PreparedTabularClassification
    from deep_learning_engineering.experiments.mlflow import MLflowRun, MLflowTracker


@dataclass(frozen=True, slots=True)
class ExperimentResult:
    """Selected model and measurements from one completed experiment."""

    model: nn.Module
    config: ExperimentConfig
    history: tuple[EpochRecord, ...]
    selected_epoch: int
    validation_metrics: EpochMetrics
    test_metrics: EpochMetrics
    duration_seconds: float
    metadata: dict[str, Any]
    artifact_path: Path


def _build_optimizer(model: nn.Module, config: ExperimentConfig) -> Optimizer:
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not parameters:
        raise ValueError("model has no trainable parameters")

    if config.optimizer == "adam":
        return torch.optim.Adam(
            parameters,
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
    if config.optimizer == "adamw":
        return torch.optim.AdamW(
            parameters,
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
    return torch.optim.SGD(
        parameters,
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
        momentum=config.momentum,
    )


def _metric_payload(metrics: EpochMetrics) -> dict[str, float | int | None]:
    return {
        "loss": metrics.loss,
        "accuracy": metrics.accuracy,
        "samples": metrics.samples,
        "batches": metrics.batches,
    }


def run_tabular_classification_experiment(
    prepared: PreparedTabularClassification,
    config: ExperimentConfig,
    *,
    model_factory: Callable[[Mapping[str, Any]], nn.Module],
    artifact_path: str | Path,
    tracker: MLflowTracker | None = None,
    code_revision: str | None = None,
) -> ExperimentResult:
    """Train, select, evaluate once, and save a tabular classification model.

    The prepared dataset must contain a distinct final test partition. Model
    selection uses validation loss only. The test loader is not passed to
    Trainer.fit and is evaluated exactly once after the best validation
    checkpoint has been restored.

    The model factory receives the JSON-compatible model_config only after all
    configured random generators have been seeded. The caller is responsible
    for making the factory's architecture/configuration pair consistent.
    """

    if prepared.test_dataset is None or prepared.test_fraction is None:
        raise ValueError("a final held-out test partition is required for this runner")
    if prepared.split.strategy != config.split_strategy:
        raise ValueError("prepared split strategy does not match the experiment configuration")
    if prepared.split_seed != config.split_seed:
        raise ValueError("prepared split seed does not match the experiment configuration")
    if not math.isclose(prepared.validation_fraction, config.validation_fraction):
        raise ValueError("prepared validation_fraction does not match the experiment configuration")
    if not math.isclose(prepared.test_fraction, config.test_fraction):
        raise ValueError("prepared test_fraction does not match the experiment configuration")

    artifact_destination = Path(artifact_path)
    if not artifact_destination.name or (
        artifact_destination.exists() and not artifact_destination.is_file()
    ):
        raise ValueError("artifact_path must identify a file path")

    seed_everything(config.seed, deterministic_algorithms=config.deterministic_algorithms)
    model = model_factory(config.to_dict()["model_config"])
    if not isinstance(model, nn.Module):
        raise TypeError("model_factory must return a torch.nn.Module")
    optimizer = _build_optimizer(model, config)
    loaders = prepared.create_loaders(batch_size=config.batch_size, seed=config.seed)
    test_loader = loaders.test
    if test_loader is None:
        raise RuntimeError("prepared test dataset did not produce a test DataLoader")

    trainer = Trainer(
        model,
        optimizer,
        nn.CrossEntropyLoss(),
        device=config.device,
        precision=config.precision,
        grad_clip_norm=config.grad_clip_norm,
        accumulate_grad_batches=config.accumulate_grad_batches,
    )
    test_indices = getattr(prepared.split, "test_indices", None)
    if test_indices is None:
        raise ValueError("the prepared dataset split does not contain test indices")

    metadata = capture_experiment_metadata(
        seed=config.seed,
        device=config.device,
        dataset_fingerprint=prepared.source_sha256,
        split_strategy=prepared.split.strategy,
        train_indices=prepared.split.train_indices,
        validation_indices=prepared.split.validation_indices,
        test_indices=test_indices,
        split_seed=prepared.split_seed,
        config=config.to_dict(),
        code_revision=code_revision,
    )
    metadata["dataset"]["preparation"] = {
        "validation_fraction": prepared.validation_fraction,
        "test_fraction": prepared.test_fraction,
        "feature_columns": list(prepared.feature_columns),
        "transformed_feature_count": len(prepared.transformed_feature_names),
        "target_column": prepared.target_column,
        "class_count": len(prepared.class_names),
    }

    preprocessing_bundle = prepared.to_preprocessing_bundle()
    metadata["preprocessing"] = {
        "bundle_schema_version": preprocessing_bundle.schema_version,
        "bundle_sha256": preprocessing_bundle.fingerprint,
        "bundle": preprocessing_bundle.to_dict(),
    }

    def execute(active_run: MLflowRun | None) -> ExperimentResult:
        start_time = time.perf_counter()
        if active_run is not None:
            active_run.log_params(
                {
                    "experiment_name": config.name,
                    "architecture": config.architecture,
                    "optimizer": config.optimizer,
                    "learning_rate": config.learning_rate,
                    "weight_decay": config.weight_decay,
                    "batch_size": config.batch_size,
                    "epochs": config.epochs,
                    "seed": config.seed,
                    "split_seed": config.split_seed,
                    "device": config.device,
                    "precision": config.precision,
                }
            )
            active_run.log_dict(config.to_dict(), artifact_file="experiment-config.json")
            active_run.log_dict(metadata, artifact_file="runtime-metadata.json")

        best_validation_loss = math.inf
        selected_epoch = 0
        best_model_state: dict[str, Tensor] = {}

        def on_epoch_end(record: EpochRecord) -> None:
            nonlocal best_validation_loss, selected_epoch, best_model_state
            if record.validation.loss < best_validation_loss:
                best_validation_loss = record.validation.loss
                selected_epoch = record.epoch
                state = model.state_dict()
                if any(not isinstance(value, Tensor) for value in state.values()):
                    raise TypeError(
                        "experiment artifacts currently require tensor-only model state_dict values"
                    )
                best_model_state = {
                    name: value.detach().cpu().clone() for name, value in state.items()
                }
            if active_run is not None:
                active_run.log_epoch(record)

        history = trainer.fit(
            loaders.train,
            loaders.validation,
            epochs=config.epochs,
            on_epoch_end=on_epoch_end,
        )
        if selected_epoch < 1 or not best_model_state:
            raise RuntimeError("training completed without a selectable validation checkpoint")

        model.load_state_dict(best_model_state, strict=True)
        validation_record = next(record for record in history if record.epoch == selected_epoch)
        test_metrics = trainer.evaluate(test_loader)
        duration_seconds = time.perf_counter() - start_time

        result_metadata = {
            **metadata,
            "selection": {
                "criterion": "minimum_validation_loss",
                "selected_epoch": selected_epoch,
                "best_validation": _metric_payload(validation_record.validation),
            },
            "test_evaluation": _metric_payload(test_metrics),
            "training": {
                "completed_epochs": len(history),
                "duration_seconds": duration_seconds,
            },
        }
        save_model_artifact(
            artifact_destination,
            model=model,
            architecture=config.architecture,
            model_config=config.to_dict()["model_config"],
            metadata=result_metadata,
        )

        if active_run is not None:
            final_metrics: dict[str, float] = {
                "selection/validation_loss": validation_record.validation.loss,
                "test/loss": test_metrics.loss,
            }
            if test_metrics.accuracy is not None:
                final_metrics["test/accuracy"] = test_metrics.accuracy
            if validation_record.validation.accuracy is not None:
                final_metrics["selection/validation_accuracy"] = (
                    validation_record.validation.accuracy
                )
            active_run.log_metrics(final_metrics, step=selected_epoch)
            active_run.log_dict(
                result_metadata["selection"]
                | {
                    "test_evaluation": result_metadata["test_evaluation"],
                    "training": result_metadata["training"],
                },
                artifact_file="final-summary.json",
            )
            active_run.log_artifact(artifact_destination, artifact_path="model")

        return ExperimentResult(
            model=model,
            config=config,
            history=tuple(history),
            selected_epoch=selected_epoch,
            validation_metrics=validation_record.validation,
            test_metrics=test_metrics,
            duration_seconds=duration_seconds,
            metadata=result_metadata,
            artifact_path=artifact_destination,
        )

    if tracker is None:
        return execute(None)

    with tracker.start_run(
        run_name=config.name,
        tags={
            "architecture": config.architecture,
            "experiment_schema_version": str(config.SCHEMA_VERSION),
        },
    ) as active_run:
        return execute(active_run)

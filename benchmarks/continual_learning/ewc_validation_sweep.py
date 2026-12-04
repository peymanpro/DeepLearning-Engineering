"""Validation-only EWC diagnostics and hyperparameter sweep for Split-MNIST.

Only the official MNIST training partition is loaded. The official test partition
is not opened, evaluated, or used for candidate selection.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import statistics
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from typing import Any, Literal

import torch
from torch import Tensor, nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from benchmarks.continual_learning.split_mnist import (
    DEFAULT_SEEDS,
    DEFAULT_TASK_CLASSES,
    _flatten_mnist_features,
    _make_dataset,
    _tensor_fingerprint_bytes,
)
from deep_learning_engineering.continual_learning import DiagonalEWC, ReservoirReplayBuffer
from deep_learning_engineering.data.contracts import TensorClassificationDataset
from deep_learning_engineering.models import MLPClassifier
from deep_learning_engineering.training.engine import Trainer
from deep_learning_engineering.utils.reproducibility import seed_everything

_EPSILON = 1e-12


@dataclass(frozen=True, slots=True)
class ValidationTask:
    """One Split-MNIST task with training and validation data only."""

    task_index: int
    class_ids: tuple[int, int]
    train_dataset: TensorClassificationDataset
    validation_dataset: TensorClassificationDataset
    train_indices: tuple[int, ...]
    validation_indices: tuple[int, ...]

    @property
    def task_id(self) -> str:
        return f"task-{self.task_index + 1}:{self.class_ids[0]}-{self.class_ids[1]}"


def build_validation_tasks(
    train_images: Tensor,
    train_labels: Tensor,
    *,
    split_seed: int = 42,
    validation_fraction: float = 0.1,
) -> tuple[ValidationTask, ...]:
    """Build deterministic task-specific train/validation partitions from MNIST train."""

    if split_seed < 0:
        raise ValueError("split_seed must be non-negative")
    if not math.isfinite(validation_fraction) or not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between zero and one")
    if train_labels.ndim != 1 or train_images.shape[0] != train_labels.shape[0]:
        raise ValueError("training images and one-dimensional labels must have equal length")
    if train_images.shape[0] < 10:
        raise ValueError("training partition must contain all ten classes")

    features = _flatten_mnist_features(train_images, name="train_images")
    targets = train_labels.to(torch.long).cpu()
    if bool((targets < 0).any()) or bool((targets > 9).any()):
        raise ValueError("train_labels must contain global digit labels from 0 to 9")

    tasks: list[ValidationTask] = []
    for task_index, class_pair in enumerate(DEFAULT_TASK_CLASSES):
        train_indices: list[int] = []
        validation_indices: list[int] = []
        for class_id in class_pair:
            class_indices = torch.nonzero(targets == class_id, as_tuple=False).flatten()
            if class_indices.numel() < 2:
                raise ValueError(
                    f"training data needs at least two examples for class {class_id}"
                )
            generator = torch.Generator().manual_seed(
                split_seed + 1009 * task_index + class_id
            )
            shuffled = class_indices[
                torch.randperm(class_indices.numel(), generator=generator)
            ]
            validation_count = max(1, int(round(shuffled.numel() * validation_fraction)))
            if validation_count >= shuffled.numel():
                validation_count = shuffled.numel() - 1
            train_indices.extend(int(value) for value in shuffled[:-validation_count])
            validation_indices.extend(int(value) for value in shuffled[-validation_count:])

        train_tuple = tuple(sorted(train_indices))
        validation_tuple = tuple(sorted(validation_indices))
        if set(train_tuple).intersection(validation_tuple):
            raise RuntimeError("training and validation partitions overlap")
        tasks.append(
            ValidationTask(
                task_index=task_index,
                class_ids=(class_pair[0], class_pair[1]),
                train_dataset=_make_dataset(features, targets, train_tuple),
                validation_dataset=_make_dataset(features, targets, validation_tuple),
                train_indices=train_tuple,
                validation_indices=validation_tuple,
            )
        )
    return tuple(tasks)


def load_validation_tasks(
    data_dir: str | Path,
    *,
    download: bool = True,
    validation_fraction: float = 0.1,
    split_seed: int = 42,
) -> tuple[tuple[ValidationTask, ...], dict[str, Any]]:
    """Load TorchVision MNIST with train=True only; never open the official test data."""

    try:
        from torchvision.datasets import MNIST
    except ImportError as error:
        raise ImportError(
            "The EWC validation sweep requires TorchVision. "
            "Install the optional vision extra with "
            "pip install deep-learning-engineering[vision]."
        ) from error

    source = MNIST(root=str(Path(data_dir)), train=True, download=download)
    tasks = build_validation_tasks(
        source.data,
        source.targets,
        split_seed=split_seed,
        validation_fraction=validation_fraction,
    )
    digest = hashlib.sha256()
    for name, value in (("train_images", source.data), ("train_labels", source.targets)):
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(_tensor_fingerprint_bytes(value))
    metadata = {
        "name": "MNIST",
        "source": "TorchVision MNIST training partition only",
        "train_samples": int(source.data.shape[0]),
        "input_shape": [1, 28, 28],
        "input_features": 784,
        "classes": 10,
        "task_classes": [list(task.class_ids) for task in tasks],
        "validation_fraction": validation_fraction,
        "split_seed": split_seed,
        "training_partition_fingerprint_sha256": digest.hexdigest(),
        "official_test_partition_loaded": False,
        "official_test_partition_evaluated": False,
    }
    return tasks, metadata


def _make_loader(
    dataset: Dataset[Any],
    *,
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> DataLoader[Any]:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=0,
        drop_last=False,
    )


def _safe_ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if abs(denominator) > _EPSILON else None


def _gradient_norm(gradients: Sequence[Tensor | None]) -> float:
    squared_norm = 0.0
    for gradient in gradients:
        if gradient is not None:
            squared_norm += float(gradient.detach().double().square().sum().item())
    return math.sqrt(squared_norm)


def _gradient_probe(
    task_loss: Tensor,
    penalty: Tensor,
    model: nn.Module,
) -> dict[str, float | None]:
    """Measure separate task and EWC gradients on one batch per epoch."""

    parameters = tuple(
        parameter for parameter in model.parameters() if parameter.requires_grad
    )
    task_gradients = torch.autograd.grad(
        task_loss, parameters, retain_graph=True, allow_unused=True
    )
    task_norm = _gradient_norm(task_gradients)
    if penalty.requires_grad:
        penalty_gradients = torch.autograd.grad(
            penalty, parameters, retain_graph=True, allow_unused=True
        )
    else:
        penalty_gradients = tuple(None for _ in parameters)
    penalty_norm = _gradient_norm(penalty_gradients)

    dot_product = 0.0
    for task_gradient, penalty_gradient in zip(
        task_gradients, penalty_gradients, strict=True
    ):
        if task_gradient is not None and penalty_gradient is not None:
            dot_product += float(
                (task_gradient.detach().double() * penalty_gradient.detach().double())
                .sum()
                .item()
            )
    cosine = (
        dot_product / (task_norm * penalty_norm)
        if task_norm > _EPSILON and penalty_norm > _EPSILON
        else None
    )
    return {
        "task_gradient_l2_norm": task_norm,
        "ewc_gradient_l2_norm": penalty_norm,
        "ewc_to_task_gradient_norm_ratio": _safe_ratio(penalty_norm, task_norm),
        "gradient_cosine_similarity": cosine,
    }


def _summarize_fisher(constraint: DiagonalEWC) -> dict[str, float | int]:
    state = constraint.state_dict()
    values = torch.cat(
        [
            tensor.detach().cpu().to(torch.float32).reshape(-1)
            for tensor in state["fisher_diagonal"].values()
        ]
    )
    if values.numel() == 0 or not bool(torch.isfinite(values).all()):
        raise FloatingPointError("Fisher summary requires finite, non-empty values")
    quantiles = torch.quantile(values, torch.tensor([0.5, 0.95, 0.99]))
    return {
        "parameter_count": int(values.numel()),
        "mean": float(values.mean().item()),
        "sample_standard_deviation": (
            float(values.std(unbiased=True).item()) if values.numel() > 1 else 0.0
        ),
        "median": float(quantiles[0].item()),
        "p95": float(quantiles[1].item()),
        "p99": float(quantiles[2].item()),
        "minimum": float(values.min().item()),
        "maximum": float(values.max().item()),
        "nonzero_fraction": float((values != 0).to(torch.float32).mean().item()),
    }


def _ewc_state_bytes(constraints: Sequence[DiagonalEWC]) -> int:
    total = 0
    for constraint in constraints:
        state = constraint.state_dict()
        tensors = [
            *state["fisher_diagonal"].values(),
            *state["reference_parameters"].values(),
        ]
        total += sum(int(value.numel() * value.element_size()) for value in tensors)
    return total


def _validation_matrix_metrics(
    matrix: Sequence[Sequence[float | None]],
) -> dict[str, Any]:
    """Summarize observed lower-triangular values; future-task cells must be null."""

    task_count = len(matrix)
    if task_count < 2 or any(len(row) != task_count for row in matrix):
        raise ValueError("validation matrix must be square with at least two tasks")
    normalized: list[list[float | None]] = []
    for stage_index, row in enumerate(matrix):
        normalized_row: list[float | None] = []
        for task_index, value in enumerate(row):
            if task_index > stage_index:
                if value is not None:
                    raise ValueError("future-task validation entries must remain null")
                normalized_row.append(None)
            else:
                if value is None or not math.isfinite(value) or not 0.0 <= value <= 1.0:
                    raise ValueError("observed validation accuracies must be finite fractions")
                normalized_row.append(float(value))
        normalized.append(normalized_row)

    def observed_accuracy(stage: int, task: int) -> float:
        value = normalized[stage][task]
        if value is None:
            raise ValueError("required validation matrix entry was not observed")
        return value

    final_values = [observed_accuracy(task_count - 1, task) for task in range(task_count)]
    forgetting = [
        max(observed_accuracy(stage, task) for stage in range(task, task_count))
        - final_values[task]
        for task in range(task_count - 1)
    ]
    backward_transfer = [
        final_values[task] - observed_accuracy(task, task)
        for task in range(task_count - 1)
    ]
    return {
        "final_task_validation_accuracies": final_values,
        "final_average_validation_accuracy": statistics.mean(final_values),
        "average_validation_forgetting": statistics.mean(forgetting),
        "validation_backward_transfer": statistics.mean(backward_transfer),
    }


def _mean(values: Sequence[float | None]) -> float | None:
    observed = [value for value in values if value is not None and math.isfinite(value)]
    return statistics.mean(observed) if observed else None


def _aggregate_metric(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        raise ValueError("cannot aggregate an empty metric collection")
    mean = statistics.mean(values)
    sample_sd = statistics.stdev(values) if len(values) > 1 else None
    interval = None
    try:
        from scipy.stats import t as student_t
    except ImportError:
        pass
    else:
        if len(values) > 1:
            standard_error = float(sample_sd) / math.sqrt(len(values))
            margin = float(student_t.ppf(0.975, df=len(values) - 1)) * standard_error
            interval = {
                "confidence_level": 0.95,
                "lower": mean - margin,
                "upper": mean + margin,
                "method": "two-sided Student-t interval across run seeds",
            }
    return {
        "mean": mean,
        "sample_standard_deviation": sample_sd,
        "confidence_interval_95": interval,
        "observations": len(values),
    }


def _run_trial(
    tasks: Sequence[ValidationTask],
    *,
    seed: int,
    ewc_strength: float,
    fisher_max_samples: int,
    epochs_per_task: int,
    batch_size: int,
    learning_rate: float,
    device: str,
) -> dict[str, Any]:
    seed_everything(seed, deterministic_algorithms=True)
    model = MLPClassifier(
        input_dim=784,
        num_classes=10,
        hidden_dims=(256, 128),
        dropout=0.1,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    constraints: list[DiagonalEWC] = []
    telemetry: dict[str, Any] = {}

    def reset_telemetry() -> None:
        telemetry.clear()
        telemetry.update(
            {
                "samples": 0,
                "task_loss_weighted": 0.0,
                "penalty_weighted": 0.0,
                "total_loss_weighted": 0.0,
                "capture_probe": True,
                "gradient_probe": None,
            }
        )

    def training_loss_fn(logits: Tensor, targets: Tensor) -> Tensor:
        task_loss = criterion(logits, targets)
        penalty = task_loss.new_zeros(())
        for constraint in constraints:
            penalty = penalty + constraint.penalty(model)
        total_loss = task_loss + penalty
        sample_count = int(targets.shape[0])
        telemetry["samples"] += sample_count
        telemetry["task_loss_weighted"] += float(task_loss.detach().item()) * sample_count
        telemetry["penalty_weighted"] += float(penalty.detach().item()) * sample_count
        telemetry["total_loss_weighted"] += float(total_loss.detach().item()) * sample_count
        if telemetry["capture_probe"]:
            telemetry["gradient_probe"] = _gradient_probe(task_loss, penalty, model)
            telemetry["capture_probe"] = False
        return total_loss

    trainer = Trainer(
        model,
        optimizer,
        criterion,
        training_loss_fn=training_loss_fn,
        device=device,
        precision="fp32",
    )

    validation_matrix: list[list[float | None]] = []
    epoch_history: list[dict[str, Any]] = []
    fisher_history: list[dict[str, Any]] = []
    samples_processed = 0
    optimizer_steps = 0
    fisher_seconds_total = 0.0
    started_at = time.perf_counter()

    for task in tasks:
        train_loader = _make_loader(
            task.train_dataset,
            batch_size=batch_size,
            shuffle=True,
            seed=seed + 100_000 + task.task_index,
        )
        for epoch in range(1, epochs_per_task + 1):
            reset_telemetry()
            train_metrics = trainer.train_epoch(train_loader)
            samples = int(telemetry["samples"])
            if samples == 0:
                raise RuntimeError("training loss callback did not observe any batches")
            task_loss_mean = float(telemetry["task_loss_weighted"]) / samples
            penalty_mean = float(telemetry["penalty_weighted"]) / samples
            total_loss_mean = float(telemetry["total_loss_weighted"]) / samples
            epoch_history.append(
                {
                    "task_id": task.task_id,
                    "epoch": epoch,
                    "task_loss_mean": task_loss_mean,
                    "ewc_penalty_mean": penalty_mean,
                    "total_loss_mean": total_loss_mean,
                    "penalty_to_task_loss_ratio": _safe_ratio(penalty_mean, task_loss_mean),
                    "trainer_total_loss_mean": train_metrics.loss,
                    "train_samples": train_metrics.samples,
                    "train_batches": train_metrics.batches,
                    "gradient_probe": telemetry["gradient_probe"],
                    "gradient_probe_policy": "first training batch of this epoch",
                }
            )
            samples_processed += train_metrics.samples
            optimizer_steps += train_metrics.batches

        if task.task_index < len(tasks) - 1:
            fisher_loader = _make_loader(
                task.train_dataset,
                batch_size=batch_size,
                shuffle=True,
                seed=seed + 600_000 + task.task_index,
            )
            fisher_started = time.perf_counter()
            constraint = DiagonalEWC.estimate(
                trainer.model,
                fisher_loader,
                criterion,
                strength=ewc_strength,
                device=trainer.device,
                max_samples=fisher_max_samples,
            )
            fisher_seconds = time.perf_counter() - fisher_started
            fisher_seconds_total += fisher_seconds
            constraints.append(constraint)
            fisher_history.append(
                {
                    "completed_task": task.task_id,
                    "samples_estimated": min(fisher_max_samples, len(task.train_dataset)),
                    "elapsed_seconds": fisher_seconds,
                    "fisher_diagonal": _summarize_fisher(constraint),
                    "cumulative_ewc_state_bytes": _ewc_state_bytes(constraints),
                }
            )

        # At stage i, evaluate only validation tasks that have already been trained.
        stage_values: list[float | None] = [None] * len(tasks)
        for evaluated_task in tasks[: task.task_index + 1]:
            validation_loader = _make_loader(
                evaluated_task.validation_dataset,
                batch_size=batch_size,
                shuffle=False,
                seed=seed + 400_000 + evaluated_task.task_index,
            )
            metrics = trainer.evaluate(validation_loader)
            if metrics.accuracy is None:
                raise ValueError(f"{evaluated_task.task_id} did not produce validation accuracy")
            stage_values[evaluated_task.task_index] = metrics.accuracy
        validation_matrix.append(stage_values)

    validation_metrics = _validation_matrix_metrics(validation_matrix)
    runtime_seconds = time.perf_counter() - started_at
    probes = [
        entry["gradient_probe"]
        for entry in epoch_history
        if entry["gradient_probe"] is not None
    ]
    penalty_ratios = [
        float(entry["penalty_to_task_loss_ratio"])
        for entry in epoch_history
        if entry["penalty_to_task_loss_ratio"] is not None
    ]
    gradient_ratios = [
        float(probe["ewc_to_task_gradient_norm_ratio"])
        for probe in probes
        if probe["ewc_to_task_gradient_norm_ratio"] is not None
    ]
    return {
        "method": "per-task-diagonal-ewc",
        "seed": seed,
        "ewc_strength": ewc_strength,
        "fisher_max_samples_per_task": fisher_max_samples,
        "task_ids": [task.task_id for task in tasks],
        "task_classes": [list(task.class_ids) for task in tasks],
        "validation_accuracy_matrix": validation_matrix,
        **validation_metrics,
        "epoch_history": epoch_history,
        "fisher_history": fisher_history,
        "diagnostics": {
            "mean_penalty_to_task_loss_ratio": _mean(penalty_ratios),
            "mean_ewc_to_task_gradient_norm_ratio": _mean(gradient_ratios),
            "mean_task_gradient_l2_norm": _mean(
                [float(probe["task_gradient_l2_norm"]) for probe in probes]
            ),
            "mean_ewc_gradient_l2_norm": _mean(
                [float(probe["ewc_gradient_l2_norm"]) for probe in probes]
            ),
            "gradient_probe_count": len(probes),
            "gradient_probe_policy": "first training batch of each epoch",
        },
        "training": {
            "epochs_per_task": epochs_per_task,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "samples_processed": samples_processed,
            "optimizer_steps": optimizer_steps,
        },
        "ewc": {
            "constraint_policy": "retain and sum separate per-task diagonal Fisher constraints",
            "constraint_count": len(constraints),
            "fisher_samples_total": sum(int(item["samples_estimated"]) for item in fisher_history),
            "fisher_estimation_seconds": fisher_seconds_total,
            "state_bytes": _ewc_state_bytes(constraints),
        },
        "runtime_seconds": runtime_seconds,
        "device": device,
    }


def _replay_state_bytes(buffer: ReservoirReplayBuffer | None) -> int:
    if buffer is None:
        return 0
    state = buffer.state_dict()
    tensors: list[Tensor] = []
    for sample in state["features"]:
        if isinstance(sample, Tensor):
            tensors.append(sample)
        else:
            tensors.extend(sample.values())
    tensors.extend(state["targets"])
    return sum(int(value.numel() * value.element_size()) for value in tensors)


def _run_reference_strategy(
    tasks: Sequence[ValidationTask],
    *,
    strategy: Literal["naive", "replay"],
    seed: int,
    epochs_per_task: int,
    batch_size: int,
    learning_rate: float,
    replay_capacity: int,
    device: str,
) -> dict[str, Any]:
    """Run a validation-only Naive or Replay reference with the same task budget."""

    seed_everything(seed, deterministic_algorithms=True)
    model = MLPClassifier(
        input_dim=784,
        num_classes=10,
        hidden_dims=(256, 128),
        dropout=0.1,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    trainer = Trainer(
        model,
        optimizer,
        criterion,
        device=device,
        precision="fp32",
    )
    replay_buffer = (
        ReservoirReplayBuffer(replay_capacity, seed=seed) if strategy == "replay" else None
    )

    validation_matrix: list[list[float | None]] = []
    task_history: list[dict[str, Any]] = []
    current_samples_processed = 0
    replay_samples_processed = 0
    optimizer_steps = 0
    started_at = time.perf_counter()

    for task in tasks:
        replay_count = 0
        active_dataset: Dataset[Any] = task.train_dataset
        if replay_buffer is not None and len(replay_buffer) > 0:
            replay_features, replay_targets = replay_buffer.sample(len(replay_buffer))
            if not isinstance(replay_features, Tensor):
                raise TypeError("Split-MNIST replay controls require tensor feature samples")
            replay_dataset = TensorClassificationDataset(replay_features, replay_targets)
            active_dataset = ConcatDataset([task.train_dataset, replay_dataset])
            replay_count = len(replay_dataset)

        train_loader = _make_loader(
            active_dataset,
            batch_size=batch_size,
            shuffle=True,
            seed=seed
            + (100_000 if strategy == "naive" else 300_000)
            + task.task_index,
        )
        epoch_records: list[dict[str, Any]] = []
        for epoch in range(1, epochs_per_task + 1):
            metrics = trainer.train_epoch(train_loader)
            current_samples_processed += len(task.train_dataset)
            replay_samples_processed += replay_count
            optimizer_steps += metrics.batches
            epoch_records.append(
                {
                    "epoch": epoch,
                    "loss": metrics.loss,
                    "accuracy": metrics.accuracy,
                    "samples": metrics.samples,
                    "batches": metrics.batches,
                }
            )

        if replay_buffer is not None:
            replay_buffer.add_batch(task.train_dataset.features, task.train_dataset.targets)

        stage_values: list[float | None] = [None] * len(tasks)
        for evaluated_task in tasks[: task.task_index + 1]:
            validation_loader = _make_loader(
                evaluated_task.validation_dataset,
                batch_size=batch_size,
                shuffle=False,
                seed=seed + 400_000 + evaluated_task.task_index,
            )
            metrics = trainer.evaluate(validation_loader)
            if metrics.accuracy is None:
                raise ValueError(f"{evaluated_task.task_id} did not produce validation accuracy")
            stage_values[evaluated_task.task_index] = metrics.accuracy
        validation_matrix.append(stage_values)
        task_history.append(
            {
                "task_id": task.task_id,
                "current_train_samples": len(task.train_dataset),
                "replay_samples_per_epoch": replay_count,
                "memory_samples_after_task": len(replay_buffer) if replay_buffer else 0,
                "epochs": epoch_records,
            }
        )

    validation_metrics = _validation_matrix_metrics(validation_matrix)
    runtime_seconds = time.perf_counter() - started_at
    return {
        "method": strategy,
        "seed": seed,
        "task_ids": [task.task_id for task in tasks],
        "task_classes": [list(task.class_ids) for task in tasks],
        "validation_accuracy_matrix": validation_matrix,
        **validation_metrics,
        "per_task_history": task_history,
        "training": {
            "epochs_per_task": epochs_per_task,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "current_samples_processed": current_samples_processed,
            "replay_samples_processed": replay_samples_processed,
            "total_samples_processed": current_samples_processed + replay_samples_processed,
            "optimizer_steps": optimizer_steps,
        },
        "replay": {
            "capacity": replay_capacity if replay_buffer is not None else 0,
            "retained_samples": len(replay_buffer) if replay_buffer is not None else 0,
            "sampling_policy": "Algorithm R reservoir sampling" if replay_buffer else "none",
            "state_bytes": _replay_state_bytes(replay_buffer),
        },
        "runtime_seconds": runtime_seconds,
        "device": device,
    }


def _paired_comparison(
    selected_runs: Sequence[dict[str, Any]],
    reference_runs: Sequence[dict[str, Any]],
    *,
    reference_method: str,
) -> dict[str, Any]:
    """Calculate paired per-seed EWC-minus-reference validation differences."""

    selected_by_seed = {int(run["seed"]): run for run in selected_runs}
    reference_by_seed = {
        int(run["seed"]): run for run in reference_runs if run["method"] == reference_method
    }
    if not selected_by_seed or selected_by_seed.keys() != reference_by_seed.keys():
        raise ValueError("selected EWC and reference runs must have identical seed sets")

    seeds = sorted(selected_by_seed)
    accuracy_differences = [
        float(selected_by_seed[seed]["final_average_validation_accuracy"])
        - float(reference_by_seed[seed]["final_average_validation_accuracy"])
        for seed in seeds
    ]
    forgetting_differences = [
        float(selected_by_seed[seed]["average_validation_forgetting"])
        - float(reference_by_seed[seed]["average_validation_forgetting"])
        for seed in seeds
    ]
    return {
        "reference_method": reference_method,
        "seeds": seeds,
        "final_average_validation_accuracy_difference_ewc_minus_reference": {
            **_aggregate_metric(accuracy_differences),
            "per_seed": dict(zip(seeds, accuracy_differences, strict=True)),
        },
        "average_validation_forgetting_difference_ewc_minus_reference": {
            **_aggregate_metric(forgetting_differences),
            "per_seed": dict(zip(seeds, forgetting_differences, strict=True)),
        },
    }


def _aggregate_configurations(runs: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[float, int], list[dict[str, Any]]] = {}
    for run in runs:
        key = (float(run["ewc_strength"]), int(run["fisher_max_samples_per_task"]))
        groups.setdefault(key, []).append(run)

    summaries: list[dict[str, Any]] = []
    for (strength, budget), group in sorted(groups.items()):
        diagnostics = [run["diagnostics"] for run in group]
        summaries.append(
            {
                "ewc_strength": strength,
                "fisher_max_samples_per_task": budget,
                "seed_count": len(group),
                "final_average_validation_accuracy": _aggregate_metric(
                    [float(run["final_average_validation_accuracy"]) for run in group]
                ),
                "average_validation_forgetting": _aggregate_metric(
                    [float(run["average_validation_forgetting"]) for run in group]
                ),
                "validation_backward_transfer": _aggregate_metric(
                    [float(run["validation_backward_transfer"]) for run in group]
                ),
                "runtime_seconds": _aggregate_metric(
                    [float(run["runtime_seconds"]) for run in group]
                ),
                "penalty_to_task_loss_ratio": _aggregate_metric(
                    [
                        float(value)
                        for item in diagnostics
                        if (value := item["mean_penalty_to_task_loss_ratio"]) is not None
                    ]
                ),
                "ewc_to_task_gradient_norm_ratio": _aggregate_metric(
                    [
                        float(value)
                        for item in diagnostics
                        if (value := item["mean_ewc_to_task_gradient_norm_ratio"]) is not None
                    ]
                ),
                "mean_ewc_state_bytes": _aggregate_metric(
                    [float(run["ewc"]["state_bytes"]) for run in group]
                ),
                "mean_fisher_estimation_seconds": _aggregate_metric(
                    [float(run["ewc"]["fisher_estimation_seconds"]) for run in group]
                ),
            }
        )
    return summaries


def _select_best_configuration(
    summaries: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Accuracy first; validation forgetting and runtime are tie-breaks."""

    if not summaries:
        raise ValueError("at least one configuration summary is required")
    ranked = sorted(
        summaries,
        key=lambda item: (
            -float(item["final_average_validation_accuracy"]["mean"]),
            float(item["average_validation_forgetting"]["mean"]),
            float(item["runtime_seconds"]["mean"]),
            float(item["ewc_strength"]),
            int(item["fisher_max_samples_per_task"]),
        ),
    )
    return dict(ranked[0])


def _write_results(
    output_dir: Path,
    *,
    dataset_metadata: dict[str, Any],
    configuration: dict[str, Any],
    runs: Sequence[dict[str, Any]],
    reference_runs: Sequence[dict[str, Any]],
    summaries: Sequence[dict[str, Any]],
    selected: dict[str, Any],
    paired_comparisons: dict[str, Any],
    runtime_metadata: dict[str, Any],
) -> dict[str, Any]:
    reference_summaries: dict[str, dict[str, Any]] = {}
    for method in ("naive", "replay"):
        group = [run for run in reference_runs if run["method"] == method]
        if not group:
            raise ValueError(f"no paired reference runs were produced for {method}")
        reference_summaries[method] = {
            "seed_count": len(group),
            "final_average_validation_accuracy": _aggregate_metric(
                [float(run["final_average_validation_accuracy"]) for run in group]
            ),
            "average_validation_forgetting": _aggregate_metric(
                [float(run["average_validation_forgetting"]) for run in group]
            ),
            "runtime_seconds": _aggregate_metric(
                [float(run["runtime_seconds"]) for run in group]
            ),
            "total_samples_processed": _aggregate_metric(
                [float(run["training"]["total_samples_processed"]) for run in group]
            ),
            "optimizer_steps": _aggregate_metric(
                [float(run["training"]["optimizer_steps"]) for run in group]
            ),
            "replay_state_bytes": _aggregate_metric(
                [float(run["replay"]["state_bytes"]) for run in group]
            ),
        }
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "benchmark": "split-mnist-ewc-validation-only-sweep",
        "protocol": "B-validation-only-ewc-tuning",
        "dataset": dataset_metadata,
        "configuration": configuration,
        "runtime": runtime_metadata,
        "runs": list(runs),
        "reference_runs": list(reference_runs),
        "reference_summaries": reference_summaries,
        "configuration_summaries": list(summaries),
        "selected_configuration": selected,
        "paired_comparisons": paired_comparisons,
        "selection_rule": (
            "maximize mean final average validation accuracy; break ties by lower mean "
            "validation average forgetting, then lower mean runtime"
        ),
        "test_policy": "official MNIST test partition was not loaded or evaluated",
    }
    results_path = output_dir / "results.json"
    temporary_results = output_dir / "results.json.tmp"
    temporary_results.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary_results.replace(results_path)

    csv_path = output_dir / "results.csv"
    fieldnames = [
        "method",
        "seed",
        "ewc_strength",
        "fisher_max_samples_per_task",
        "final_average_validation_accuracy",
        "average_validation_forgetting",
        "validation_backward_transfer",
        "mean_penalty_to_task_loss_ratio",
        "mean_ewc_to_task_gradient_norm_ratio",
        "fisher_estimation_seconds",
        "ewc_state_bytes",
        "runtime_seconds",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=fieldnames)
        writer.writeheader()
        for run in runs:
            writer.writerow(
                {
                    "method": run["method"],
                    "seed": run["seed"],
                    "ewc_strength": run["ewc_strength"],
                    "fisher_max_samples_per_task": run["fisher_max_samples_per_task"],
                    "final_average_validation_accuracy": run[
                        "final_average_validation_accuracy"
                    ],
                    "average_validation_forgetting": run["average_validation_forgetting"],
                    "validation_backward_transfer": run["validation_backward_transfer"],
                    "mean_penalty_to_task_loss_ratio": run["diagnostics"][
                        "mean_penalty_to_task_loss_ratio"
                    ],
                    "mean_ewc_to_task_gradient_norm_ratio": run["diagnostics"][
                        "mean_ewc_to_task_gradient_norm_ratio"
                    ],
                    "fisher_estimation_seconds": run["ewc"]["fisher_estimation_seconds"],
                    "ewc_state_bytes": run["ewc"]["state_bytes"],
                    "runtime_seconds": run["runtime_seconds"],
                }
            )

        for run in reference_runs:
            writer.writerow(
                {
                    "method": run["method"],
                    "seed": run["seed"],
                    "ewc_strength": "",
                    "fisher_max_samples_per_task": "",
                    "final_average_validation_accuracy": run[
                        "final_average_validation_accuracy"
                    ],
                    "average_validation_forgetting": run["average_validation_forgetting"],
                    "validation_backward_transfer": run["validation_backward_transfer"],
                    "mean_penalty_to_task_loss_ratio": "",
                    "mean_ewc_to_task_gradient_norm_ratio": "",
                    "fisher_estimation_seconds": 0.0,
                    "ewc_state_bytes": 0,
                    "runtime_seconds": run["runtime_seconds"],
                }
            )

    lines = [
        "# Split-MNIST EWC Validation-Only Sweep",
        "",
        "**Status:** completed exploratory validation-only study.",
        "",
        "## Protocol",
        "",
        "- Only the official MNIST training partition was loaded.",
        "- No official test images or labels were loaded or evaluated.",
        "- Task partitions and task order were fixed across all candidates.",
        "- Future-task validation partitions were not read until their task was trained.",
        "- All candidates used the same fixed epoch budget; no early stopping was performed.",
        "- Every candidate and every seed is retained in results.json.",
        "",
        "The predeclared selection rule was to maximize mean final average validation accuracy;",
        "ties are broken by lower mean validation average forgetting, then lower runtime.",
        "",
        "## Candidate comparison",
        "",
        (
            "| Strength | Fisher samples/task | Final validation accuracy | "
            "Average forgetting | Runtime |"
        ),
        "|---:|---:|---:|---:|---:|",
    ]
    for item in summaries:
        accuracy = item["final_average_validation_accuracy"]
        forgetting = item["average_validation_forgetting"]
        runtime = item["runtime_seconds"]
        lines.append(
            f"| {item['ewc_strength']:g} | {item['fisher_max_samples_per_task']} | "
            f"{accuracy['mean']:.4f} ± {accuracy['sample_standard_deviation'] or 0.0:.4f} | "
            f"{forgetting['mean']:.4f} ± "
            f"{forgetting['sample_standard_deviation'] or 0.0:.4f} | "
            f"{runtime['mean']:.2f} s |"
        )
    lines.extend(
        [
            "",
            "## Validation-only reference strategies",
            "",
            "| Method | Final average validation accuracy | Average forgetting | Runtime | "
            "Samples processed | Optimizer steps | Replay memory |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for method in ("naive", "replay"):
        item = reference_summaries[method]
        accuracy = item["final_average_validation_accuracy"]
        forgetting = item["average_validation_forgetting"]
        runtime = item["runtime_seconds"]
        samples = item["total_samples_processed"]
        steps = item["optimizer_steps"]
        memory = item["replay_state_bytes"]
        lines.append(
            f"| {method} | {accuracy['mean']:.4f} ± "
            f"{accuracy['sample_standard_deviation'] or 0.0:.4f} | "
            f"{forgetting['mean']:.4f} ± "
            f"{forgetting['sample_standard_deviation'] or 0.0:.4f} | "
            f"{runtime['mean']:.2f} s | {samples['mean']:.0f} | "
            f"{steps['mean']:.0f} | {memory['mean']:.0f} bytes |"
        )
    lines.extend(
        [
            "",
            "## Paired selected-EWC comparisons",
            "",
            "Differences are selected EWC minus each reference, paired by run seed. "
            "Positive accuracy is better; negative forgetting is better.",
            "",
            "| Reference | Accuracy difference (percentage points) | Forgetting difference |",
            "|---|---:|---:|",
        ]
    )
    for method in ("naive", "replay"):
        comparison = paired_comparisons[method]
        accuracy = comparison[
            "final_average_validation_accuracy_difference_ewc_minus_reference"
        ]
        forgetting = comparison[
            "average_validation_forgetting_difference_ewc_minus_reference"
        ]
        accuracy_sd = accuracy["sample_standard_deviation"]
        forgetting_sd = forgetting["sample_standard_deviation"]
        accuracy_sd_text = 0.0 if accuracy_sd is None else accuracy_sd * 100.0
        forgetting_sd_text = 0.0 if forgetting_sd is None else forgetting_sd
        lines.append(
            f"| {method} | {accuracy['mean'] * 100.0:.2f} ± "
            f"{accuracy_sd_text:.2f} pp | {forgetting['mean']:.4f} ± "
            f"{forgetting_sd_text:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Selected configuration",
            "",
            f"- EWC strength: {selected['ewc_strength']:g}",
            f"- Fisher samples per completed task: {selected['fisher_max_samples_per_task']}",
            "- Selection used validation metrics only.",
            "",
            "## Diagnostics",
            "",
            "| Strength | Fisher budget | Penalty/task loss | EWC/task gradient norm |",
            "|---:|---:|---:|---:|",
        ]
    )
    for item in summaries:
        penalty_ratio = item["penalty_to_task_loss_ratio"]["mean"]
        gradient_ratio = item["ewc_to_task_gradient_norm_ratio"]["mean"]
        lines.append(
            f"| {item['ewc_strength']:g} | {item['fisher_max_samples_per_task']} | "
            f"{penalty_ratio if penalty_ratio is not None else 'n/a'} | "
            f"{gradient_ratio if gradient_ratio is not None else 'n/a'} |"
        )
    lines.extend(
        [
            "",
            "The loss and gradient ratios summarize first-batch probes from every training epoch.",
            "Per-epoch task loss, scaled EWC penalty, total loss, per-task Fisher distributions,",
            (
                "Fisher-estimation time, memory, and lower-triangular validation matrices "
                "are in results.json."
            ),
            "",
            "## Provenance and limitations",
            "",
            (
                "- Training partition fingerprint: "
                f"{dataset_metadata['training_partition_fingerprint_sha256']}"
            ),
            f"- Split seed: {dataset_metadata['split_seed']}",
            f"- Seeds: {configuration['seeds']}",
            f"- Code revision: {runtime_metadata['code_revision']}",
            f"- Python: {runtime_metadata['python']}",
            f"- PyTorch: {runtime_metadata['torch']}",
            f"- Device: {runtime_metadata['device']}",
            "",
            (
                "This is an exploratory study on the same MNIST training source as the "
                "earlier Split-MNIST experiment."
            ),
            (
                "It is not independent confirmation of the previously published test results."
            ),
            "Confirmatory claims require a distinct untouched dataset or benchmark.",
        ]
    )
    report_path = output_dir / "report.md"
    temporary_report = output_dir / "report.md.tmp"
    temporary_report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temporary_report.replace(report_path)
    return payload


def run_ewc_validation_sweep(
    tasks: Sequence[ValidationTask],
    *,
    dataset_metadata: dict[str, Any],
    output_dir: str | Path,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    ewc_strengths: Sequence[float] = (0.0, 1.0, 10.0, 100.0),
    fisher_budgets: Sequence[int] = (256, 1024),
    epochs_per_task: int = 3,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    replay_capacity: int = 500,
    device: str = "cpu",
) -> dict[str, Any]:
    """Run EWC candidates plus paired Naive/Replay validation-only controls."""

    if len(tasks) != 5:
        raise ValueError("Split-MNIST sweep requires exactly five validation tasks")
    if [list(task.class_ids) for task in tasks] != [list(pair) for pair in DEFAULT_TASK_CLASSES]:
        raise ValueError("tasks must follow the conventional five-task Split-MNIST order")
    if len(seeds) < 5:
        raise ValueError("EWC validation study requires at least five run seeds")
    if len(set(seeds)) != len(seeds):
        raise ValueError("seeds must contain unique values")
    if any(isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 for seed in seeds):
        raise ValueError("seeds must be non-negative integers")
    if not ewc_strengths or len(set(ewc_strengths)) != len(ewc_strengths):
        raise ValueError("ewc_strengths must contain unique values")
    if any(not math.isfinite(value) or value < 0.0 for value in ewc_strengths):
        raise ValueError("EWC strengths must be finite and non-negative")
    if not fisher_budgets or len(set(fisher_budgets)) != len(fisher_budgets):
        raise ValueError("fisher_budgets must contain unique values")
    if any(
        isinstance(value, bool) or not isinstance(value, Integral) or value < 1
        for value in fisher_budgets
    ):
        raise ValueError("Fisher budgets must be positive integers")
    if epochs_per_task < 1 or batch_size < 1 or replay_capacity < 1:
        raise ValueError("epochs_per_task, batch_size, and replay_capacity must be positive")
    if not math.isfinite(learning_rate) or learning_rate <= 0.0:
        raise ValueError("learning_rate must be finite and greater than zero")
    if dataset_metadata.get("official_test_partition_loaded") is not False:
        raise ValueError("sweep metadata must confirm that MNIST test data was not loaded")

    output_destination = Path(output_dir)
    output_destination.mkdir(parents=True, exist_ok=True)
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
        code_revision = revision.stdout.strip() if revision.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        code_revision = None

    reference_runs: list[dict[str, Any]] = []
    reference_strategies: tuple[Literal["naive", "replay"], ...] = ("naive", "replay")
    for strategy in reference_strategies:
        for seed in seeds:
            reference_runs.append(
                _run_reference_strategy(
                    tasks,
                    strategy=strategy,
                    seed=seed,
                    epochs_per_task=epochs_per_task,
                    batch_size=batch_size,
                    learning_rate=learning_rate,
                    replay_capacity=replay_capacity,
                    device=device,
                )
            )

    runs: list[dict[str, Any]] = []
    for fisher_budget in fisher_budgets:
        for strength in ewc_strengths:
            for seed in seeds:
                runs.append(
                    _run_trial(
                        tasks,
                        seed=seed,
                        ewc_strength=float(strength),
                        fisher_max_samples=int(fisher_budget),
                        epochs_per_task=epochs_per_task,
                        batch_size=batch_size,
                        learning_rate=learning_rate,
                        device=device,
                    )
                )

    summaries = _aggregate_configurations(runs)
    selected = _select_best_configuration(summaries)
    selected_runs = [
        run
        for run in runs
        if float(run["ewc_strength"]) == float(selected["ewc_strength"])
        and int(run["fisher_max_samples_per_task"])
        == int(selected["fisher_max_samples_per_task"])
    ]
    paired_comparisons = {
        strategy: _paired_comparison(
            selected_runs,
            reference_runs,
            reference_method=strategy,
        )
        for strategy in ("naive", "replay")
    }
    configuration = {
        "seeds": list(seeds),
        "ewc_strengths": list(ewc_strengths),
        "fisher_budgets": list(fisher_budgets),
        "task_classes": [list(pair) for pair in DEFAULT_TASK_CLASSES],
        "split_seed": dataset_metadata["split_seed"],
        "validation_fraction": dataset_metadata["validation_fraction"],
        "epochs_per_task": epochs_per_task,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "replay_capacity": replay_capacity,
        "optimizer": "AdamW",
        "weight_decay": 1e-4,
        "model": {
            "architecture": "MLPClassifier",
            "input_dim": 784,
            "num_classes": 10,
            "hidden_dims": [256, 128],
            "dropout": 0.1,
        },
        "validation_policy": (
            "At each stage, evaluate only current and previously learned tasks; do not "
            "access future-task validation data before its task is trained."
        ),
        "test_policy": "official MNIST test partition is not loaded or evaluated",
        "selection_rule": (
            "maximize mean final average validation accuracy; break ties by lower mean "
            "validation average forgetting, then lower mean runtime"
        ),
    }
    runtime_metadata = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "device": device,
        "code_revision": code_revision,
    }
    return _write_results(
        output_destination,
        dataset_metadata=dataset_metadata,
        configuration=configuration,
        runs=runs,
        reference_runs=reference_runs,
        summaries=summaries,
        selected=selected,
        paired_comparisons=paired_comparisons,
        runtime_metadata=runtime_metadata,
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/mnist"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/benchmarks/ewc-validation-sweep"),
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument(
        "--ewc-strengths",
        type=float,
        nargs="+",
        default=[0.0, 1.0, 10.0, 100.0],
    )
    parser.add_argument(
        "--fisher-budgets",
        type=int,
        nargs="+",
        default=[256, 1024],
    )
    parser.add_argument("--epochs-per-task", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--replay-capacity", type=int, default=500)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--download",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Download MNIST training data when not cached (use --no-download offline).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if len(args.seeds) < 5:
        raise SystemExit("use at least five distinct seeds for the exploratory sweep")
    tasks, metadata = load_validation_tasks(
        args.data_dir,
        download=args.download,
        validation_fraction=args.validation_fraction,
        split_seed=args.split_seed,
    )
    payload = run_ewc_validation_sweep(
        tasks,
        dataset_metadata=metadata,
        output_dir=args.output_dir,
        seeds=args.seeds,
        ewc_strengths=args.ewc_strengths,
        fisher_budgets=args.fisher_budgets,
        epochs_per_task=args.epochs_per_task,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        replay_capacity=args.replay_capacity,
        device=args.device,
    )
    print(
        f"Completed {len(payload['runs'])} EWC candidates and "
        f"{len(payload['reference_runs'])} paired reference trials."
    )
    print(f"Selected configuration: {payload['selected_configuration']}")
    print(f"Results: {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Executable class-incremental Split-MNIST benchmark.

The benchmark compares naive sequential fine-tuning, reservoir replay, and
per-task diagonal-EWC constraints under one shared ten-class output head.

Run from the repository root:
    python -m benchmarks.continual_learning.split_mnist --data-dir data/mnist
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import torch
from torch import Tensor, nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from deep_learning_engineering.continual_learning import (
    DiagonalEWC,
    ReservoirReplayBuffer,
    average_forgetting,
    backward_transfer,
    forward_transfer,
)
from deep_learning_engineering.data.contracts import TensorClassificationDataset
from deep_learning_engineering.experiments.mlflow import MLflowTracker
from deep_learning_engineering.models import MLPClassifier
from deep_learning_engineering.serving.artifacts import save_model_artifact
from deep_learning_engineering.training.engine import EpochRecord, Trainer
from deep_learning_engineering.utils.reproducibility import seed_everything

Strategy = Literal["naive", "replay", "ewc"]
DEFAULT_TASK_CLASSES: tuple[tuple[int, int], ...] = (
    (0, 1),
    (2, 3),
    (4, 5),
    (6, 7),
    (8, 9),
)
DEFAULT_SEEDS = (11, 22, 33, 44, 55)
DEFAULT_STRATEGIES: tuple[Strategy, ...] = ("naive", "replay", "ewc")


@dataclass(frozen=True, slots=True)
class SplitMNISTTask:
    """One two-class task with disjoint train, validation, and test samples."""

    task_index: int
    class_ids: tuple[int, int]
    train_dataset: TensorClassificationDataset
    validation_dataset: TensorClassificationDataset
    test_dataset: TensorClassificationDataset

    @property
    def task_id(self) -> str:
        return f"task-{self.task_index + 1}:{self.class_ids[0]}-{self.class_ids[1]}"


def _flatten_mnist_features(images: Tensor, *, name: str) -> Tensor:
    images = images.detach().cpu()
    if images.ndim == 3 and tuple(images.shape[1:]) == (28, 28):
        flattened = images.reshape(images.shape[0], 784)
    elif images.ndim == 2 and images.shape[1] == 784:
        flattened = images
    else:
        raise ValueError(f"{name} must have shape (samples, 28, 28) or (samples, 784)")

    if flattened.dtype == torch.uint8:
        normalized = flattened.to(torch.float32).div(255.0)
    elif flattened.is_floating_point():
        normalized = flattened.to(torch.float32)
    else:
        raise TypeError(f"{name} must use uint8 or a floating-point dtype")
    if not bool(torch.isfinite(normalized).all()):
        raise ValueError(f"{name} must contain only finite pixel values")
    if bool((normalized < 0.0).any()) or bool((normalized > 1.0).any()):
        raise ValueError(f"{name} floating-point pixels must be normalized to [0, 1]")
    return normalized.contiguous()


def _make_dataset(
    features: Tensor,
    labels: Tensor,
    indices: Sequence[int],
) -> TensorClassificationDataset:
    if not indices:
        raise ValueError("each task partition must contain at least one sample")
    index_tensor = torch.tensor(indices, dtype=torch.long)
    return TensorClassificationDataset(
        features.index_select(0, index_tensor),
        labels.index_select(0, index_tensor).to(torch.long),
    )


def build_split_mnist_tasks(
    train_images: Tensor,
    train_labels: Tensor,
    test_images: Tensor,
    test_labels: Tensor,
    *,
    seed: int = 42,
    validation_fraction: float = 0.1,
    task_classes: Sequence[Sequence[int]] = DEFAULT_TASK_CLASSES,
) -> tuple[SplitMNISTTask, ...]:
    """Build deterministic two-class tasks while preserving global digit labels.

    The caller supplies the original MNIST train and test partitions. Each
    training class is split independently into train and validation subsets.
    The official test partition is kept untouched and used only for continual-
    learning evaluation, never for optimization or model selection.
    """

    if seed < 0:
        raise ValueError("seed must be non-negative")
    if not math.isfinite(validation_fraction) or not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between zero and one")
    normalized_task_classes = tuple(tuple(int(label) for label in pair) for pair in task_classes)
    if len(normalized_task_classes) != 5:
        raise ValueError("Split MNIST must contain exactly five two-class tasks")
    if any(len(pair) != 2 or pair[0] == pair[1] for pair in normalized_task_classes):
        raise ValueError("every Split-MNIST task must contain two distinct classes")
    flattened_labels = [label for pair in normalized_task_classes for label in pair]
    if sorted(flattened_labels) != list(range(10)):
        raise ValueError("task classes must partition the ten global MNIST labels exactly once")

    if train_labels.ndim != 1 or test_labels.ndim != 1:
        raise ValueError("train_labels and test_labels must be one-dimensional")
    if train_images.shape[0] != train_labels.shape[0]:
        raise ValueError("train images and labels must have the same number of samples")
    if test_images.shape[0] != test_labels.shape[0]:
        raise ValueError("test images and labels must have the same number of samples")
    if train_images.shape[0] < 10 or test_images.shape[0] < 10:
        raise ValueError("train and test partitions must contain all ten classes")

    train_features = _flatten_mnist_features(train_images, name="train_images")
    test_features = _flatten_mnist_features(test_images, name="test_images")
    train_targets = train_labels.to(torch.long).cpu()
    test_targets = test_labels.to(torch.long).cpu()
    if bool((train_targets < 0).any()) or bool((train_targets > 9).any()):
        raise ValueError("train_labels must contain global digit labels from 0 to 9")
    if bool((test_targets < 0).any()) or bool((test_targets > 9).any()):
        raise ValueError("test_labels must contain global digit labels from 0 to 9")

    tasks: list[SplitMNISTTask] = []
    for task_index, class_pair in enumerate(normalized_task_classes):
        task_train_indices: list[int] = []
        task_validation_indices: list[int] = []
        task_test_indices: list[int] = []

        for class_id in class_pair:
            train_indices = torch.nonzero(train_targets == class_id, as_tuple=False).flatten()
            test_indices = torch.nonzero(test_targets == class_id, as_tuple=False).flatten()
            if train_indices.numel() < 2:
                raise ValueError(f"training data needs at least two examples for class {class_id}")
            if test_indices.numel() < 1:
                raise ValueError(f"test data has no examples for class {class_id}")

            generator = torch.Generator().manual_seed(seed + 1009 * task_index + class_id)
            shuffled = train_indices[torch.randperm(train_indices.numel(), generator=generator)]
            validation_count = max(1, int(round(shuffled.numel() * validation_fraction)))
            if validation_count >= shuffled.numel():
                validation_count = shuffled.numel() - 1
            task_train_indices.extend(int(value) for value in shuffled[:-validation_count])
            task_validation_indices.extend(int(value) for value in shuffled[-validation_count:])
            task_test_indices.extend(int(value) for value in test_indices)

        tasks.append(
            SplitMNISTTask(
                task_index=task_index,
                class_ids=(class_pair[0], class_pair[1]),
                train_dataset=_make_dataset(train_features, train_targets, task_train_indices),
                validation_dataset=_make_dataset(
                    train_features,
                    train_targets,
                    task_validation_indices,
                ),
                test_dataset=_make_dataset(test_features, test_targets, task_test_indices),
            )
        )
    return tuple(tasks)


def _tensor_fingerprint_bytes(value: Tensor) -> bytes:
    contiguous = value.detach().cpu().contiguous()
    try:
        return contiguous.numpy().tobytes()
    except (ImportError, RuntimeError):
        buffer = io.BytesIO()
        torch.save(contiguous, buffer)
        return buffer.getvalue()


def fingerprint_mnist_tensors(
    train_images: Tensor,
    train_labels: Tensor,
    test_images: Tensor,
    test_labels: Tensor,
) -> str:
    """Return a SHA-256 digest over the source MNIST tensors and their shapes."""

    digest = hashlib.sha256()
    for name, value in (
        ("train_images", train_images),
        ("train_labels", train_labels),
        ("test_images", test_images),
        ("test_labels", test_labels),
    ):
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(_tensor_fingerprint_bytes(value))
    return digest.hexdigest()


def load_split_mnist(
    data_dir: str | Path,
    *,
    download: bool = True,
    validation_fraction: float = 0.1,
    split_seed: int = 42,
) -> tuple[tuple[SplitMNISTTask, ...], dict[str, Any]]:
    """Load the official MNIST train/test partitions through TorchVision."""

    try:
        from torchvision.datasets import MNIST
    except ImportError as error:
        raise ImportError(
            "The Split-MNIST benchmark requires TorchVision. "
            "Install the optional vision extra with "
            "pip install deep-learning-engineering[vision]."
        ) from error

    destination = Path(data_dir)
    train_source = MNIST(root=str(destination), train=True, download=download)
    test_source = MNIST(root=str(destination), train=False, download=download)
    fingerprint = fingerprint_mnist_tensors(
        train_source.data,
        train_source.targets,
        test_source.data,
        test_source.targets,
    )
    tasks = build_split_mnist_tasks(
        train_source.data,
        train_source.targets,
        test_source.data,
        test_source.targets,
        seed=split_seed,
        validation_fraction=validation_fraction,
    )
    metadata = {
        "name": "MNIST",
        "source": "TorchVision MNIST dataset wrapper",
        "source_url": "http://yann.lecun.com/exdb/mnist/",
        "train_samples": int(train_source.data.shape[0]),
        "test_samples": int(test_source.data.shape[0]),
        "input_shape": [1, 28, 28],
        "input_features": 784,
        "classes": 10,
        "class_labels": list(range(10)),
        "task_classes": [list(task.class_ids) for task in tasks],
        "validation_fraction": validation_fraction,
        "split_seed": split_seed,
        "fingerprint_sha256": fingerprint,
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


def _accuracy(trainer: Trainer, loader: DataLoader[Any], *, task_id: str) -> float:
    metrics = trainer.evaluate(loader)
    if metrics.accuracy is None:
        raise ValueError(f"{task_id} did not produce classification accuracy")
    if not math.isfinite(metrics.accuracy):
        raise FloatingPointError(f"{task_id} produced non-finite accuracy")
    return metrics.accuracy


def _epoch_payload(task_id: str, record: EpochRecord) -> dict[str, Any]:
    return {
        "task_id": task_id,
        "epoch": record.epoch,
        "train": {
            "loss": record.train.loss,
            "accuracy": record.train.accuracy,
            "samples": record.train.samples,
            "batches": record.train.batches,
        },
        "validation": {
            "loss": record.validation.loss,
            "accuracy": record.validation.accuracy,
            "samples": record.validation.samples,
            "batches": record.validation.batches,
        },
        "learning_rate": record.learning_rate,
    }


def _memory_bytes(buffer: ReservoirReplayBuffer | None) -> int:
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


def _ewc_bytes(constraints: Sequence[DiagonalEWC]) -> int:
    total = 0
    for constraint in constraints:
        state = constraint.state_dict()
        tensors = [
            *state["fisher_diagonal"].values(),
            *state["reference_parameters"].values(),
        ]
        total += sum(int(value.numel() * value.element_size()) for value in tensors)
    return total


def _resolve_code_revision(repository_root: Path) -> str | None:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repository_root,
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return os.environ.get("GITHUB_SHA")
    if completed.returncode != 0:
        return os.environ.get("GITHUB_SHA")
    revision = completed.stdout.strip()
    return revision or os.environ.get("GITHUB_SHA")


def _run_strategy(
    tasks: Sequence[SplitMNISTTask],
    *,
    method: Strategy,
    seed: int,
    output_dir: Path,
    dataset_metadata: dict[str, Any],
    epochs_per_task: int,
    batch_size: int,
    learning_rate: float,
    replay_capacity: int,
    ewc_strength: float,
    fisher_max_samples: int,
    hidden_dims: Sequence[int],
    dropout: float,
    device: str,
    tracker: MLflowTracker | None,
    code_revision: str | None,
) -> dict[str, Any]:
    seed_everything(seed, deterministic_algorithms=True)
    model = MLPClassifier(
        input_dim=784,
        num_classes=10,
        hidden_dims=hidden_dims,
        dropout=dropout,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=1e-4,
    )
    criterion = nn.CrossEntropyLoss()
    ewc_constraints: list[DiagonalEWC] = []
    replay_buffer = (
        ReservoirReplayBuffer(replay_capacity, seed=seed) if method == "replay" else None
    )

    def regularized_training_loss(logits: Tensor, targets: Tensor) -> Tensor:
        base_loss = criterion(logits, targets)
        if not ewc_constraints:
            return base_loss
        regularization = base_loss.new_zeros(())
        for constraint in ewc_constraints:
            regularization = regularization + constraint.penalty(model)
        return base_loss + regularization

    trainer = Trainer(
        model,
        optimizer,
        criterion,
        training_loss_fn=regularized_training_loss if method == "ewc" else None,
        device=device,
        precision="fp32",
    )
    test_loaders = [
        _make_loader(
            task.test_dataset,
            batch_size=batch_size,
            shuffle=False,
            seed=seed + 20_000 + task.task_index,
        )
        for task in tasks
    ]
    baseline_accuracies = [
        _accuracy(trainer, loader, task_id=f"initial {task.task_id}")
        for task, loader in zip(tasks, test_loaders, strict=True)
    ]

    accuracy_matrix: list[list[float]] = []
    validation_matrix: list[list[float]] = []
    epoch_history: list[dict[str, Any]] = []
    task_memory: list[dict[str, int]] = []
    current_samples_processed = 0
    replay_samples_processed = 0
    optimizer_steps_processed = 0
    started_at = time.perf_counter()

    mlflow_context = (
        tracker.start_run(
            run_name=f"split-mnist-{method}-seed-{seed}",
            tags={
                "benchmark": "split-mnist-class-incremental",
                "strategy": method,
                "seed": str(seed),
            },
        )
        if tracker is not None
        else nullcontext(None)
    )
    with mlflow_context as active_run:
        if active_run is not None:
            active_run.log_params(
                {
                    "method": method,
                    "seed": seed,
                    "epochs_per_task": epochs_per_task,
                    "batch_size": batch_size,
                    "learning_rate": learning_rate,
                    "replay_capacity": replay_capacity if method == "replay" else 0,
                    "ewc_strength": ewc_strength if method == "ewc" else 0.0,
                    "fisher_max_samples": fisher_max_samples if method == "ewc" else 0,
                    "optimizer": "AdamW",
                    "model": "MLPClassifier",
                    "class_count": 10,
                    "task_count": len(tasks),
                    "device": device,
                }
            )
            active_run.log_dict(
                {
                    "dataset": dataset_metadata,
                    "task_classes": [list(task.class_ids) for task in tasks],
                    "protocol": "class-incremental with shared ten-class output head",
                    "model": {
                        "architecture": "MLPClassifier",
                        "input_dim": 784,
                        "num_classes": 10,
                        "hidden_dims": list(hidden_dims),
                        "dropout": dropout,
                    },
                },
                artifact_file="configuration.json",
            )

        for task in tasks:
            current_train_loader = _make_loader(
                task.train_dataset,
                batch_size=batch_size,
                shuffle=True,
                seed=seed + 100_000 + task.task_index,
            )
            validation_loader = _make_loader(
                task.validation_dataset,
                batch_size=batch_size,
                shuffle=False,
                seed=seed + 200_000 + task.task_index,
            )

            replay_count = 0
            active_train_dataset: Dataset[Any] = task.train_dataset
            if replay_buffer is not None and len(replay_buffer) > 0:
                replay_features, replay_targets = replay_buffer.sample(len(replay_buffer))
                replay_dataset = TensorClassificationDataset(replay_features, replay_targets)
                active_train_dataset = ConcatDataset([task.train_dataset, replay_dataset])
                replay_count = len(replay_dataset)

            training_loader = (
                current_train_loader
                if active_train_dataset is task.train_dataset
                else _make_loader(
                    active_train_dataset,
                    batch_size=batch_size,
                    shuffle=True,
                    seed=seed + 300_000 + task.task_index,
                )
            )

            def log_epoch(record: EpochRecord, *, task_id: str = task.task_id) -> None:
                epoch_history.append(_epoch_payload(task_id, record))
                if active_run is not None:
                    active_run.log_epoch(record)

            history = trainer.fit(
                training_loader,
                validation_loader,
                epochs=epochs_per_task,
                on_epoch_end=log_epoch,
            )
            current_samples_processed += len(task.train_dataset) * len(history)
            replay_samples_processed += replay_count * len(history)
            task_optimizer_steps = sum(record.train.batches for record in history)
            optimizer_steps_processed += task_optimizer_steps

            if replay_buffer is not None:
                replay_buffer.add_batch(
                    task.train_dataset.features,
                    task.train_dataset.targets,
                )

            fisher_samples = 0
            if method == "ewc" and task.task_index < len(tasks) - 1:
                fisher_samples = min(fisher_max_samples, len(task.train_dataset))
                ewc_constraints.append(
                    DiagonalEWC.estimate(
                        trainer.model,
                        current_train_loader,
                        criterion,
                        strength=ewc_strength,
                        device=trainer.device,
                        max_samples=fisher_max_samples,
                    )
                )

            stage_test_accuracy = [
                _accuracy(trainer, loader, task_id=f"test {evaluated_task.task_id}")
                for evaluated_task, loader in zip(tasks, test_loaders, strict=True)
            ]
            accuracy_matrix.append(stage_test_accuracy)

            stage_validation_accuracy: list[float] = []
            for evaluated_task in tasks:
                validation_metrics = trainer.evaluate(
                    _make_loader(
                        evaluated_task.validation_dataset,
                        batch_size=batch_size,
                        shuffle=False,
                        seed=seed + 400_000 + evaluated_task.task_index,
                    )
                )
                if validation_metrics.accuracy is None:
                    raise ValueError(
                        f"validation {evaluated_task.task_id} did not produce accuracy"
                    )
                stage_validation_accuracy.append(validation_metrics.accuracy)
            validation_matrix.append(stage_validation_accuracy)

            task_memory.append(
                {
                    "task_index": task.task_index,
                    "current_train_samples": len(task.train_dataset),
                    "replay_samples_per_epoch": replay_count,
                    "memory_samples_after_task": len(replay_buffer) if replay_buffer else 0,
                    "ewc_constraints_after_task": len(ewc_constraints),
                    "ewc_fisher_samples": fisher_samples,
                    "optimizer_steps": task_optimizer_steps,
                    "ewc_state_bytes_after_task": _ewc_bytes(ewc_constraints),
                }
            )
            if active_run is not None:
                active_run.log_metrics(
                    {
                        "continual/test_average_accuracy": statistics.mean(stage_test_accuracy),
                        "continual/test_task_accuracy": stage_test_accuracy[task.task_index],
                    },
                    step=task.task_index + 1,
                )

        duration_seconds = time.perf_counter() - started_at
        final_accuracies = accuracy_matrix[-1]
        average_accuracy = statistics.mean(final_accuracies)
        result: dict[str, Any] = {
            "method": method,
            "seed": seed,
            "task_ids": [task.task_id for task in tasks],
            "task_classes": [list(task.class_ids) for task in tasks],
            "accuracy_matrix": accuracy_matrix,
            "validation_accuracy_matrix": validation_matrix,
            "baseline_accuracies": baseline_accuracies,
            "final_task_accuracies": final_accuracies,
            "average_accuracy": average_accuracy,
            "backward_transfer": backward_transfer(accuracy_matrix),
            "forward_transfer": forward_transfer(accuracy_matrix, baseline_accuracies),
            "average_forgetting": average_forgetting(accuracy_matrix),
            "duration_seconds": duration_seconds,
            "training": {
                "epochs_per_task": epochs_per_task,
                "batch_size": batch_size,
                "learning_rate": learning_rate,
                "current_samples_processed": current_samples_processed,
                "replay_samples_processed": replay_samples_processed,
                "total_samples_processed": current_samples_processed + replay_samples_processed,
                "optimizer_steps": optimizer_steps_processed,
            },
            "replay": {
                "capacity": replay_capacity if method == "replay" else 0,
                "retained_samples": len(replay_buffer) if replay_buffer else 0,
                "sampling_policy": "Algorithm R reservoir sampling" if replay_buffer else "none",
                "samples_processed": replay_samples_processed,
                "state_bytes": _memory_bytes(replay_buffer),
            },
            "ewc": {
                "constraint_policy": (
                    "retain and sum one diagonal Fisher constraint per completed task"
                    if method == "ewc"
                    else "not used"
                ),
                "strength": ewc_strength if method == "ewc" else 0.0,
                "max_fisher_samples_per_task": fisher_max_samples if method == "ewc" else 0,
                "constraint_count": len(ewc_constraints),
                "state_bytes": _ewc_bytes(ewc_constraints),
            },
            "per_task_memory": task_memory,
            "epoch_history": epoch_history,
            "code_revision": code_revision,
            "device": device,
        }

        model_config = {
            "input_dim": 784,
            "num_classes": 10,
            "hidden_dims": list(hidden_dims),
            "dropout": dropout,
        }
        artifact_relative = Path("models") / method / f"seed-{seed}.pt"
        artifact_path = output_dir / artifact_relative
        save_model_artifact(
            artifact_path,
            model=trainer.model,
            architecture="mlp",
            model_config=model_config,
            metadata={
                "benchmark": "split-mnist-class-incremental",
                "method": method,
                "seed": seed,
                "dataset_fingerprint": dataset_metadata["fingerprint_sha256"],
                "task_classes": result["task_classes"],
                "average_accuracy": average_accuracy,
                "backward_transfer": result["backward_transfer"],
                "forward_transfer": result["forward_transfer"],
                "average_forgetting": result["average_forgetting"],
                "code_revision": code_revision,
            },
        )
        result["artifact"] = artifact_relative.as_posix()

        if active_run is not None:
            active_run.log_metrics(
                {
                    "final/average_accuracy": average_accuracy,
                    "final/backward_transfer": result["backward_transfer"],
                    "final/forward_transfer": result["forward_transfer"],
                    "final/average_forgetting": result["average_forgetting"],
                    "final/runtime_seconds": duration_seconds,
                },
                step=len(tasks),
            )
            active_run.log_dict(result, artifact_file="result.json")
            active_run.log_artifact(artifact_path, artifact_path="model")

    return result


def _aggregate(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        raise ValueError("cannot aggregate an empty metric collection")
    try:
        from scipy.stats import t as student_t
    except ImportError:
        confidence_interval = None
    else:
        if len(values) < 2:
            confidence_interval = None
        else:
            mean = statistics.mean(values)
            standard_error = statistics.stdev(values) / math.sqrt(len(values))
            margin = float(student_t.ppf(0.975, df=len(values) - 1)) * standard_error
            confidence_interval = {
                "confidence_level": 0.95,
                "lower": mean - margin,
                "upper": mean + margin,
                "method": "two-sided Student-t interval across independent seeds",
            }
    return {
        "mean": statistics.mean(values),
        "sample_standard_deviation": statistics.stdev(values) if len(values) > 1 else None,
        "confidence_interval_95": confidence_interval,
        "observations": len(values),
    }


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as output:
            output.write(content)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary_name, path)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)


def _write_results(
    output_dir: Path,
    *,
    dataset_metadata: dict[str, Any],
    configuration: dict[str, Any],
    runs: list[dict[str, Any]],
    runtime_metadata: dict[str, Any],
) -> dict[str, Any]:
    aggregate: dict[str, Any] = {}
    for method in DEFAULT_STRATEGIES:
        selected = [run for run in runs if run["method"] == method]
        if not selected:
            continue
        aggregate[method] = {
            metric: _aggregate([float(run[metric]) for run in selected])
            for metric in (
                "average_accuracy",
                "backward_transfer",
                "forward_transfer",
                "average_forgetting",
                "duration_seconds",
            )
        }

    payload = {
        "schema_version": 1,
        "benchmark": "split-mnist-class-incremental",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "dataset": dataset_metadata,
        "protocol": configuration,
        "runtime": runtime_metadata,
        "aggregate": aggregate,
        "runs": runs,
        "scientific_limitations": [
            (
                "Split-MNIST is a small class-incremental benchmark and does not establish "
                "general continual-learning performance."
            ),
            (
                "The shared ten-class output head is used at inference; task identity is not "
                "provided to the model."
            ),
            (
                "Naive, Replay, and EWC use the same initialization seed, task order, data "
                "partitions, model, and current-task epoch budget."
            ),
            "Replay processes additional examples; its extra sample budget is reported explicitly.",
            (
                "EWC retains separate per-task diagonal Fisher constraints; this is not "
                "Online EWC consolidation."
            ),
            (
                "Diagonal EWC approximates parameter importance and may be inaccurate when "
                "parameter correlations matter."
            ),
            (
                "Reservoir replay is a uniform bounded sample of the observed stream and "
                "does not guarantee class balance."
            ),
            (
                "Test accuracy is evaluated after every task for forgetting metrics but is "
                "never used for optimization or model selection."
            ),
        ],
    }
    _atomic_write(
        output_dir / "results.json",
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
    )

    columns = [
        "method",
        "seed",
        "average_accuracy",
        "backward_transfer",
        "forward_transfer",
        "average_forgetting",
        "duration_seconds",
        "current_samples_processed",
        "replay_samples_processed",
        "total_samples_processed",
        "optimizer_steps",
        "memory_capacity",
        "memory_retained_samples",
        "memory_state_bytes",
        "ewc_constraint_count",
        "ewc_state_bytes",
        "artifact",
        "code_revision",
        "device",
    ]
    from io import StringIO

    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    for run in runs:
        writer.writerow(
            {
                **run,
                "current_samples_processed": run["training"]["current_samples_processed"],
                "replay_samples_processed": run["training"]["replay_samples_processed"],
                "total_samples_processed": run["training"]["total_samples_processed"],
                "optimizer_steps": run["training"]["optimizer_steps"],
                "memory_capacity": run["replay"]["capacity"],
                "memory_retained_samples": run["replay"]["retained_samples"],
                "memory_state_bytes": run["replay"]["state_bytes"],
                "ewc_constraint_count": run["ewc"]["constraint_count"],
                "ewc_state_bytes": run["ewc"]["state_bytes"],
            }
        )
    _atomic_write(output_dir / "results.csv", buffer.getvalue())

    report_lines = [
        "# Split-MNIST Class-Incremental Benchmark",
        "",
        f"- Dataset fingerprint: `{dataset_metadata['fingerprint_sha256']}`",
        f"- Seeds: {', '.join(str(seed) for seed in configuration['seeds'])}",
        f"- Task stream: {configuration['task_classes']}",
        "- Inference protocol: one shared ten-class output head; no task identity.",
        f"- Model: MLPClassifier(hidden_dims={configuration['model']['hidden_dims']}).",
        f"- Training budget: {configuration['epochs_per_task']} epochs per task, "
        f"batch size {configuration['batch_size']}.",
        "",
        "## Aggregate results",
        "",
        "| Method | Average accuracy | BWT | FWT | Average forgetting | Runtime (s) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for method, metrics in aggregate.items():
        report_lines.append(
            "| {method} | {accuracy:.4f} ± {accuracy_sd} | {bwt:.4f} | "
            "{fwt:.4f} | {forgetting:.4f} | {runtime:.1f} |".format(
                method=method,
                accuracy=metrics["average_accuracy"]["mean"],
                accuracy_sd=(
                    f"{metrics['average_accuracy']['sample_standard_deviation']:.4f}"
                    if metrics["average_accuracy"]["sample_standard_deviation"] is not None
                    else "n/a"
                ),
                bwt=metrics["backward_transfer"]["mean"],
                fwt=metrics["forward_transfer"]["mean"],
                forgetting=metrics["average_forgetting"]["mean"],
                runtime=metrics["duration_seconds"]["mean"],
            )
        )
    report_lines.extend(
        [
            "",
            "## Protocol and interpretation",
            "",
            "The five tasks introduce digits (0,1), (2,3), (4,5), (6,7), and (8,9) "
            "sequentially. All methods use the same ten-class output layer, model "
            "architecture, initialization seed, data partitions, and number of epochs "
            "for each current task. Validation data is monitored during training. "
            "The test accuracy matrix is computed after every task for continual-learning "
            "metrics and is never used to update parameters or select hyperparameters.",
            "",
            "Replay uses Algorithm R reservoir sampling with a fixed memory capacity. "
            "The number of replay samples processed and the resulting memory footprint "
            "are reported. EWC estimates a diagonal empirical Fisher from each completed "
            "task and retains one separate quadratic constraint per task. The constraints "
            "are summed during optimization; this is not Online EWC.",
            "",
            "## Limitations",
            "",
            "This is a controlled benchmark on one small image dataset, not evidence that "
            "any strategy solves catastrophic forgetting generally. The MLP baseline is "
            "intentionally modest. Diagonal EWC ignores parameter correlations, and "
            "reservoir replay does not enforce class-balanced memory. Results depend on "
            "the selected seeds, epoch budget, memory capacity, optimizer, and hardware. "
            "When the optional SciPy dependency is available, a 95% Student-t interval "
            "is reported; otherwise the report contains the mean and sample standard "
            "deviation only.",
            "",
            "## Artifacts",
            "",
            "Per-run model artifacts are written beneath the `models/` directory. "
            "The JSON and CSV files include per-seed metrics, task-by-task accuracy "
            "matrices, replay/EWC state accounting, runtime metadata, and code revision.",
            "",
        ]
    )
    _atomic_write(output_dir / "report.md", "\n".join(report_lines))
    return payload


def run_split_mnist_benchmark(
    tasks: Sequence[SplitMNISTTask],
    *,
    dataset_metadata: dict[str, Any],
    output_dir: str | Path,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    strategies: Sequence[Strategy] = DEFAULT_STRATEGIES,
    epochs_per_task: int = 3,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    replay_capacity: int = 500,
    ewc_strength: float = 10.0,
    fisher_max_samples: int = 256,
    hidden_dims: Sequence[int] = (256, 128),
    dropout: float = 0.1,
    validation_fraction: float = 0.1,
    device: str = "cpu",
    mlflow_tracking_uri: str | None = None,
    mlflow_experiment_name: str = "DeepLearning-Engineering / Split MNIST",
    code_revision: str | None = None,
) -> dict[str, Any]:
    """Run naive, replay, and EWC strategies across independent random seeds."""

    if len(tasks) != 5:
        raise ValueError("Split-MNIST benchmark requires exactly five tasks")
    expected_classes = [list(pair) for pair in DEFAULT_TASK_CLASSES]
    actual_classes = [list(task.class_ids) for task in tasks]
    if actual_classes != expected_classes:
        raise ValueError("tasks must follow the conventional five-task Split-MNIST order")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must contain at least one unique value")
    if any(isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 for seed in seeds):
        raise ValueError("seeds must be non-negative integers")
    if not strategies or any(method not in DEFAULT_STRATEGIES for method in strategies):
        raise ValueError("strategies must be selected from: naive, replay, ewc")
    if len(set(strategies)) != len(strategies):
        raise ValueError("strategies must not contain duplicates")
    if epochs_per_task < 1 or batch_size < 1:
        raise ValueError("epochs_per_task and batch_size must be positive")
    if not math.isfinite(learning_rate) or learning_rate <= 0.0:
        raise ValueError("learning_rate must be finite and greater than zero")
    if replay_capacity < 1:
        raise ValueError("replay_capacity must be greater than zero")
    if not math.isfinite(ewc_strength) or ewc_strength < 0.0:
        raise ValueError("ewc_strength must be finite and non-negative")
    if fisher_max_samples < 1:
        raise ValueError("fisher_max_samples must be greater than zero")
    if not hidden_dims or any(width < 1 for width in hidden_dims):
        raise ValueError("hidden_dims must contain positive integers")
    if not 0.0 <= dropout < 1.0:
        raise ValueError("dropout must be in the range [0, 1)")
    if not math.isfinite(validation_fraction) or not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between zero and one")

    output_destination = Path(output_dir)
    output_destination.mkdir(parents=True, exist_ok=True)
    repository_root = Path(__file__).resolve().parents[2]
    selected_revision = code_revision or _resolve_code_revision(repository_root)
    tracker = (
        MLflowTracker(
            experiment_name=mlflow_experiment_name,
            tracking_uri=mlflow_tracking_uri,
        )
        if mlflow_tracking_uri is not None
        else None
    )

    configuration = {
        "seeds": list(seeds),
        "strategies": list(strategies),
        "task_classes": expected_classes,
        "class_count": 10,
        "task_count": 5,
        "class_incremental": True,
        "task_identity_at_inference": False,
        "epochs_per_task": epochs_per_task,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "optimizer": "AdamW",
        "weight_decay": 1e-4,
        "replay_capacity": replay_capacity,
        "ewc_strength": ewc_strength,
        "fisher_max_samples": fisher_max_samples,
        "validation_fraction": validation_fraction,
        "model": {
            "architecture": "MLPClassifier",
            "input_dim": 784,
            "num_classes": 10,
            "hidden_dims": list(hidden_dims),
            "dropout": dropout,
        },
        "model_selection": "fixed epoch budget; validation metrics are monitored only",
        "test_evaluation": (
            "evaluate all task test partitions after each task; never optimize on test"
        ),
    }

    runs: list[dict[str, Any]] = []
    for seed in seeds:
        for method in strategies:
            run = _run_strategy(
                tasks,
                method=method,
                seed=seed,
                output_dir=output_destination,
                dataset_metadata=dataset_metadata,
                epochs_per_task=epochs_per_task,
                batch_size=batch_size,
                learning_rate=learning_rate,
                replay_capacity=replay_capacity,
                ewc_strength=ewc_strength,
                fisher_max_samples=fisher_max_samples,
                hidden_dims=hidden_dims,
                dropout=dropout,
                device=device,
                tracker=tracker,
                code_revision=selected_revision,
            )
            runs.append(run)

    runtime_metadata = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "device": device,
        "code_revision": selected_revision,
    }
    return _write_results(
        output_destination,
        dataset_metadata=dataset_metadata,
        configuration=configuration,
        runs=runs,
        runtime_metadata=runtime_metadata,
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/mnist"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/benchmarks/split-mnist"),
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument(
        "--strategies",
        nargs="+",
        choices=DEFAULT_STRATEGIES,
        default=list(DEFAULT_STRATEGIES),
    )
    parser.add_argument("--epochs-per-task", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--replay-capacity", type=int, default=500)
    parser.add_argument("--ewc-strength", type=float, default=10.0)
    parser.add_argument("--fisher-max-samples", type=int, default=256)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--download",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Download MNIST when it is not already present (use --no-download offline).",
    )
    parser.add_argument("--mlflow-uri", default=None)
    parser.add_argument(
        "--mlflow-experiment",
        default="DeepLearning-Engineering / Split MNIST",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if len(args.seeds) < 5:
        raise SystemExit("use at least five distinct seeds for the full benchmark")
    tasks, dataset_metadata = load_split_mnist(
        args.data_dir,
        download=args.download,
        validation_fraction=args.validation_fraction,
        split_seed=42,
    )
    payload = run_split_mnist_benchmark(
        tasks,
        dataset_metadata=dataset_metadata,
        output_dir=args.output_dir,
        seeds=args.seeds,
        strategies=tuple(args.strategies),
        epochs_per_task=args.epochs_per_task,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        replay_capacity=args.replay_capacity,
        ewc_strength=args.ewc_strength,
        fisher_max_samples=args.fisher_max_samples,
        validation_fraction=args.validation_fraction,
        device=args.device,
        mlflow_tracking_uri=args.mlflow_uri,
        mlflow_experiment_name=args.mlflow_experiment,
    )
    print(f"Completed {len(payload['runs'])} strategy/seed runs.")
    print(f"Results: {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

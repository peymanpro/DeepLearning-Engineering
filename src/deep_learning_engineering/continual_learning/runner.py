"""Task-sequence orchestration for continual-learning evaluation."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TypeAlias

from torch.utils.data import DataLoader

from deep_learning_engineering.continual_learning.metrics import (
    average_forgetting,
    backward_transfer,
    forward_transfer,
)
from deep_learning_engineering.training.engine import BatchLike, EpochRecord, Trainer

EpochCallback: TypeAlias = Callable[[str, EpochRecord], None]


@dataclass(frozen=True, slots=True)
class ContinualLearningTask:
    """One sequential task with independent training and validation loaders."""

    task_id: str
    train_loader: DataLoader[BatchLike]
    validation_loader: DataLoader[BatchLike]

    def __post_init__(self) -> None:
        if not self.task_id.strip():
            raise ValueError("task_id must not be empty")


@dataclass(frozen=True, slots=True)
class ContinualLearningResult:
    """Accuracy matrix and standard summary metrics from a task sequence."""

    task_ids: tuple[str, ...]
    accuracy_matrix: tuple[tuple[float, ...], ...]
    baseline_accuracies: tuple[float, ...]
    histories: tuple[tuple[EpochRecord, ...], ...]

    @property
    def backward_transfer(self) -> float:
        return backward_transfer(self.accuracy_matrix)

    @property
    def average_forgetting(self) -> float:
        return average_forgetting(self.accuracy_matrix)

    @property
    def forward_transfer(self) -> float:
        return forward_transfer(self.accuracy_matrix, self.baseline_accuracies)

    @property
    def final_accuracies(self) -> tuple[float, ...]:
        return self.accuracy_matrix[-1]


def run_task_sequence(
    trainer: Trainer,
    tasks: Sequence[ContinualLearningTask],
    *,
    epochs_per_task: int,
    on_epoch_end: EpochCallback | None = None,
) -> ContinualLearningResult:
    """Train sequential tasks and evaluate every task after each training stage.

    A baseline evaluation is recorded on all task validation sets before any
    task is trained. After training task i, the model is evaluated on every
    task j. This produces the square stage-by-task accuracy matrix consumed by
    the BWT/FWT/average-forgetting metrics.

    The runner does not decide how rehearsal or regularization is performed.
    Supply task-specific loaders and compose EWC/replay into the training loss
    or datasets explicitly. Future-task validation is used only for the
    forward-transfer protocol; it must never be used for optimization or
    checkpoint/model selection.
    """

    if not tasks:
        raise ValueError("tasks must contain at least one task")
    if epochs_per_task < 1:
        raise ValueError("epochs_per_task must be at least one")
    identifiers = [task.task_id for task in tasks]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("task_id values must be unique")

    baseline_scores: list[float] = []
    for task in tasks:
        metrics = trainer.evaluate(task.validation_loader)
        if metrics.accuracy is None:
            raise ValueError(
                f"task {task.task_id!r} validation loader did not produce classification accuracy"
            )
        if not math.isfinite(metrics.accuracy):
            raise FloatingPointError(f"task {task.task_id!r} produced non-finite accuracy")
        baseline_scores.append(metrics.accuracy)

    accuracy_rows: list[tuple[float, ...]] = []
    histories: list[tuple[EpochRecord, ...]] = []
    for task in tasks:
        callback: Callable[[EpochRecord], None] | None = None
        if on_epoch_end is not None:

            def notify_epoch(record: EpochRecord, task_id: str = task.task_id) -> None:
                on_epoch_end(task_id, record)

            callback = notify_epoch

        task_history = trainer.fit(
            task.train_loader,
            task.validation_loader,
            epochs=epochs_per_task,
            on_epoch_end=callback,
        )
        histories.append(tuple(task_history))

        stage_scores: list[float] = []
        for evaluated_task in tasks:
            metrics = trainer.evaluate(evaluated_task.validation_loader)
            if metrics.accuracy is None:
                raise ValueError(
                    f"task {evaluated_task.task_id!r} did not produce classification accuracy"
                )
            if not math.isfinite(metrics.accuracy):
                raise FloatingPointError(
                    f"task {evaluated_task.task_id!r} produced non-finite accuracy"
                )
            stage_scores.append(metrics.accuracy)
        accuracy_rows.append(tuple(stage_scores))

    return ContinualLearningResult(
        task_ids=tuple(identifiers),
        accuracy_matrix=tuple(accuracy_rows),
        baseline_accuracies=tuple(baseline_scores),
        histories=tuple(histories),
    )

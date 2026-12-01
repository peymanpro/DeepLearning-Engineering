"""Standard task-sequence metrics for continual-learning evaluation."""

from __future__ import annotations

from collections.abc import Sequence
import math

AccuracyMatrix = Sequence[Sequence[float]]


def _validate_accuracy_matrix(accuracy_matrix: AccuracyMatrix) -> int:
    task_count = len(accuracy_matrix)
    if task_count == 0:
        raise ValueError("accuracy_matrix must contain at least one task")
    for row in accuracy_matrix:
        if len(row) != task_count:
            raise ValueError("accuracy_matrix must be square")
        if any(not math.isfinite(value) for value in row):
            raise ValueError("accuracy_matrix values must be finite")
    return task_count


def backward_transfer(accuracy_matrix: AccuracyMatrix) -> float:
    """Measure the average change in earlier-task accuracy after later learning.

    Rows represent the training stage and columns represent the evaluated task.
    Positive values indicate that learning later tasks improved earlier tasks.
    """

    task_count = _validate_accuracy_matrix(accuracy_matrix)
    if task_count == 1:
        return 0.0
    final_row = accuracy_matrix[-1]
    return sum(
        final_row[task_index] - accuracy_matrix[task_index][task_index]
        for task_index in range(task_count - 1)
    ) / (task_count - 1)


def average_forgetting(accuracy_matrix: AccuracyMatrix) -> float:
    """Measure average peak-to-final accuracy loss on previously learned tasks."""

    task_count = _validate_accuracy_matrix(accuracy_matrix)
    if task_count == 1:
        return 0.0
    final_row = accuracy_matrix[-1]
    forgetting = []
    for task_index in range(task_count - 1):
        best_accuracy = max(
            accuracy_matrix[stage][task_index]
            for stage in range(task_index, task_count)
        )
        forgetting.append(best_accuracy - final_row[task_index])
    return sum(forgetting) / len(forgetting)


def forward_transfer(
    accuracy_matrix: AccuracyMatrix,
    baseline_accuracies: Sequence[float],
) -> float:
    """Measure pre-training transfer to each future task against its baseline.

    For task j > 0, accuracy_matrix[j - 1][j] is measured after learning tasks
    0..j-1 but before training task j. Baselines must use the same evaluation
    protocol and scale.
    """

    task_count = _validate_accuracy_matrix(accuracy_matrix)
    if len(baseline_accuracies) != task_count:
        raise ValueError("baseline_accuracies must contain one value per task")
    if any(not math.isfinite(value) for value in baseline_accuracies):
        raise ValueError("baseline_accuracies values must be finite")
    if task_count == 1:
        return 0.0
    return sum(
        accuracy_matrix[task_index - 1][task_index] - baseline_accuracies[task_index]
        for task_index in range(1, task_count)
    ) / (task_count - 1)

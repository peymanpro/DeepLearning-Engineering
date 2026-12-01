"""Tests for sequential task training and continual-learning metrics."""

import pytest

torch = pytest.importorskip("torch")

from deep_learning_engineering.continual_learning import (  # noqa: E402
    ContinualLearningTask,
    run_task_sequence,
)
from deep_learning_engineering.training import Trainer  # noqa: E402


def make_task(task_id: str, feature_index: int):
    torch.manual_seed(100 + feature_index)
    features = torch.randn(48, 4)
    targets = (features[:, feature_index] > 0).long()
    train = torch.utils.data.TensorDataset(features[:36], targets[:36])
    validation = torch.utils.data.TensorDataset(features[36:], targets[36:])
    train_loader = torch.utils.data.DataLoader(train, batch_size=12, shuffle=False)
    validation_loader = torch.utils.data.DataLoader(validation, batch_size=12, shuffle=False)
    return ContinualLearningTask(task_id, train_loader, validation_loader)


def test_task_sequence_records_square_accuracy_matrix_and_transfer_metrics() -> None:
    torch.manual_seed(77)
    model = torch.nn.Linear(4, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    trainer = Trainer(model, optimizer, torch.nn.CrossEntropyLoss())
    tasks = [make_task("feature-0", 0), make_task("feature-1", 1)]
    completed_epochs = []

    result = run_task_sequence(
        trainer,
        tasks,
        epochs_per_task=2,
        on_epoch_end=lambda task_id, record: completed_epochs.append((task_id, record.epoch)),
    )

    assert result.task_ids == ("feature-0", "feature-1")
    assert len(result.accuracy_matrix) == 2
    assert all(len(row) == 2 for row in result.accuracy_matrix)
    assert len(result.baseline_accuracies) == 2
    assert len(result.histories) == 2
    assert completed_epochs == [
        ("feature-0", 1),
        ("feature-0", 2),
        ("feature-1", 1),
        ("feature-1", 2),
    ]
    assert -1.0 <= result.backward_transfer <= 1.0
    assert -1.0 <= result.forward_transfer <= 1.0
    assert -1.0 <= result.average_forgetting <= 1.0


def test_task_sequence_rejects_duplicate_ids_and_invalid_epochs() -> None:
    task = make_task("task", 0)
    torch.manual_seed(3)
    model = torch.nn.Linear(4, 2)
    trainer = Trainer(
        model,
        torch.optim.SGD(model.parameters(), lr=0.1),
        torch.nn.CrossEntropyLoss(),
    )

    with pytest.raises(ValueError, match="unique"):
        run_task_sequence(trainer, [task, task], epochs_per_task=1)
    with pytest.raises(ValueError, match="at least one"):
        run_task_sequence(trainer, [task], epochs_per_task=0)

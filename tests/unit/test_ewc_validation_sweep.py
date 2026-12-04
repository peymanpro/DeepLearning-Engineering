"""Tests for validation-only EWC diagnostics and the sweep protocol."""

import pytest

torch = pytest.importorskip("torch")

from benchmarks.continual_learning.ewc_validation_sweep import (  # noqa: E402
    _paired_comparison,
    _select_best_configuration,
    _validation_matrix_metrics,
    build_validation_tasks,
)


def test_validation_matrix_metrics_accept_only_observed_lower_triangle() -> None:
    matrix = [
        [0.80, None, None],
        [0.70, 0.75, None],
        [0.65, 0.70, 0.90],
    ]

    metrics = _validation_matrix_metrics(matrix)

    assert metrics["final_average_validation_accuracy"] == pytest.approx(0.75)
    assert metrics["average_validation_forgetting"] == pytest.approx(0.10)
    assert metrics["validation_backward_transfer"] == pytest.approx(-0.10)
    assert metrics["final_task_validation_accuracies"] == pytest.approx([0.65, 0.70, 0.90])


def test_validation_matrix_metrics_reject_future_task_peeking() -> None:
    matrix = [
        [0.80, 0.20, None],
        [0.70, 0.75, None],
        [0.65, 0.70, 0.90],
    ]

    with pytest.raises(ValueError, match="future-task"):
        _validation_matrix_metrics(matrix)


def test_validation_matrix_metrics_reject_missing_observed_value() -> None:
    matrix = [
        [0.80, None, None],
        [None, 0.75, None],
        [0.65, 0.70, 0.90],
    ]

    with pytest.raises(ValueError, match="observed validation"):
        _validation_matrix_metrics(matrix)


def test_validation_task_builder_keeps_train_and_validation_indices_disjoint() -> None:
    images = torch.randint(0, 256, (100, 28, 28), dtype=torch.uint8)
    labels = torch.tensor([label for label in range(10) for _ in range(10)])

    tasks = build_validation_tasks(
        images,
        labels,
        split_seed=42,
        validation_fraction=0.2,
    )

    assert len(tasks) == 5
    for task in tasks:
        assert set(task.train_indices).isdisjoint(task.validation_indices)
        assert len(task.train_dataset) + len(task.validation_dataset) == 20
        assert set(task.train_dataset.targets.tolist()) == set(task.class_ids)
        assert set(task.validation_dataset.targets.tolist()) == set(task.class_ids)



def test_paired_comparison_uses_same_seed_and_reports_ewc_minus_reference() -> None:
    selected = [
        {
            "seed": 11,
            "final_average_validation_accuracy": 0.70,
            "average_validation_forgetting": 0.20,
        },
        {
            "seed": 22,
            "final_average_validation_accuracy": 0.75,
            "average_validation_forgetting": 0.15,
        },
    ]
    reference = [
        {
            "method": "naive",
            "seed": 11,
            "final_average_validation_accuracy": 0.60,
            "average_validation_forgetting": 0.30,
        },
        {
            "method": "naive",
            "seed": 22,
            "final_average_validation_accuracy": 0.65,
            "average_validation_forgetting": 0.25,
        },
    ]

    comparison = _paired_comparison(
        selected,
        reference,
        reference_method="naive",
    )

    accuracy = comparison[
        "final_average_validation_accuracy_difference_ewc_minus_reference"
    ]
    forgetting = comparison[
        "average_validation_forgetting_difference_ewc_minus_reference"
    ]
    assert comparison["seeds"] == [11, 22]
    assert accuracy["per_seed"] == pytest.approx({11: 0.10, 22: 0.10})
    assert accuracy["mean"] == pytest.approx(0.10)
    assert forgetting["per_seed"] == pytest.approx({11: -0.10, 22: -0.10})
    assert forgetting["mean"] == pytest.approx(-0.10)


def test_paired_comparison_rejects_mismatched_seed_sets() -> None:
    selected = [
        {
            "seed": 11,
            "final_average_validation_accuracy": 0.70,
            "average_validation_forgetting": 0.20,
        }
    ]
    reference = [
        {
            "method": "replay",
            "seed": 22,
            "final_average_validation_accuracy": 0.60,
            "average_validation_forgetting": 0.30,
        }
    ]

    with pytest.raises(ValueError, match="identical seed sets"):
        _paired_comparison(
            selected,
            reference,
            reference_method="replay",
        )

def test_configuration_selection_is_accuracy_first_and_forgetting_second() -> None:
    summaries = [
        {
            "ewc_strength": 1.0,
            "fisher_max_samples_per_task": 256,
            "final_average_validation_accuracy": {"mean": 0.70},
            "average_validation_forgetting": {"mean": 0.10},
            "runtime_seconds": {"mean": 5.0},
        },
        {
            "ewc_strength": 10.0,
            "fisher_max_samples_per_task": 1024,
            "final_average_validation_accuracy": {"mean": 0.75},
            "average_validation_forgetting": {"mean": 0.15},
            "runtime_seconds": {"mean": 8.0},
        },
        {
            "ewc_strength": 100.0,
            "fisher_max_samples_per_task": 256,
            "final_average_validation_accuracy": {"mean": 0.75},
            "average_validation_forgetting": {"mean": 0.12},
            "runtime_seconds": {"mean": 9.0},
        },
    ]

    selected = _select_best_configuration(summaries)

    assert selected["ewc_strength"] == 100.0
    assert selected["fisher_max_samples_per_task"] == 256

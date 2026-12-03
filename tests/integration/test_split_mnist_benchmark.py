"""Synthetic integration tests for the Split-MNIST benchmark protocol."""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")

from benchmarks.continual_learning.split_mnist import (  # noqa: E402
    DEFAULT_TASK_CLASSES,
    build_split_mnist_tasks,
    run_split_mnist_benchmark,
)


def make_synthetic_mnist() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(887)
    train_images = torch.zeros(200, 28, 28, dtype=torch.uint8)
    train_labels = torch.arange(10, dtype=torch.long).repeat_interleave(20)
    test_images = torch.zeros(100, 28, 28, dtype=torch.uint8)
    test_labels = torch.arange(10, dtype=torch.long).repeat_interleave(10)

    for label in range(10):
        train_indices = torch.nonzero(train_labels == label, as_tuple=False).flatten()
        test_indices = torch.nonzero(test_labels == label, as_tuple=False).flatten()
        row = (label * 2) % 20
        column = (label * 3) % 20
        train_images[train_indices, row : row + 8, column : column + 8] = 220
        test_images[test_indices, row : row + 8, column : column + 8] = 220
        train_images[train_indices] = (
            (
                train_images[train_indices].to(torch.int16)
                + torch.randint(
                    0,
                    20,
                    (20, 28, 28),
                    generator=generator,
                    dtype=torch.int16,
                )
            )
            .clamp(0, 255)
            .to(torch.uint8)
        )
        test_images[test_indices] = (
            (
                test_images[test_indices].to(torch.int16)
                + torch.randint(
                    0,
                    20,
                    (10, 28, 28),
                    generator=generator,
                    dtype=torch.int16,
                )
            )
            .clamp(0, 255)
            .to(torch.uint8)
        )

    return train_images, train_labels, test_images, test_labels


def test_split_mnist_task_builder_preserves_global_classes_and_partitions() -> None:
    train_images, train_labels, test_images, test_labels = make_synthetic_mnist()
    tasks = build_split_mnist_tasks(
        train_images,
        train_labels,
        test_images,
        test_labels,
        seed=37,
        validation_fraction=0.2,
    )

    assert [task.class_ids for task in tasks] == list(DEFAULT_TASK_CLASSES)
    for task in tasks:
        expected = set(task.class_ids)
        assert set(task.train_dataset.targets.tolist()) == expected
        assert set(task.validation_dataset.targets.tolist()) == expected
        assert set(task.test_dataset.targets.tolist()) == expected
        assert task.train_dataset.features.shape[1] == 784
        assert task.train_dataset.features.dtype == torch.float32
        assert task.train_dataset.targets.dtype == torch.int64
        assert torch.all(task.train_dataset.features >= 0.0)
        assert torch.all(task.train_dataset.features <= 1.0)


def test_split_mnist_benchmark_trains_naive_replay_and_ewc(tmp_path) -> None:
    previous_thread_count = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        train_images, train_labels, test_images, test_labels = make_synthetic_mnist()
        tasks = build_split_mnist_tasks(
            train_images,
            train_labels,
            test_images,
            test_labels,
            seed=19,
            validation_fraction=0.2,
        )
        payload = run_split_mnist_benchmark(
            tasks,
            dataset_metadata={
                "name": "synthetic-mnist-smoke",
                "fingerprint_sha256": "synthetic-test-fingerprint",
            },
            output_dir=tmp_path,
            seeds=(7,),
            strategies=("naive", "replay", "ewc"),
            epochs_per_task=1,
            batch_size=16,
            learning_rate=0.003,
            replay_capacity=12,
            ewc_strength=1.0,
            fisher_max_samples=4,
            hidden_dims=(16, 8),
            dropout=0.0,
            validation_fraction=0.2,
            code_revision="test-revision",
        )
    finally:
        torch.set_num_threads(previous_thread_count)

    assert len(payload["runs"]) == 3
    runs = {run["method"]: run for run in payload["runs"]}
    for method in ("naive", "replay", "ewc"):
        run = runs[method]
        assert len(run["accuracy_matrix"]) == 5
        assert all(len(row) == 5 for row in run["accuracy_matrix"])
        assert len(run["baseline_accuracies"]) == 5
        assert run["average_accuracy"] == pytest.approx(sum(run["final_task_accuracies"]) / 5)
        assert (tmp_path / run["artifact"]).is_file()
        assert run["training"]["current_samples_processed"] > 0

    replay = runs["replay"]
    assert replay["replay"]["retained_samples"] == 12
    assert replay["replay"]["samples_processed"] > 0
    assert (
        replay["training"]["total_samples_processed"]
        > replay["training"]["current_samples_processed"]
    )
    assert replay["training"]["optimizer_steps"] > 0

    ewc = runs["ewc"]
    assert ewc["ewc"]["constraint_count"] == 4
    assert ewc["ewc"]["state_bytes"] > 0
    assert ewc["per_task_memory"][-1]["ewc_fisher_samples"] == 0
    assert ewc["training"]["optimizer_steps"] > 0
    assert ewc["validation_accuracy_matrix"]
    assert ewc["epoch_history"]

    for path in ("results.json", "results.csv", "report.md"):
        assert (tmp_path / path).is_file()
    decoded = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert decoded["protocol"]["class_incremental"] is True
    assert decoded["protocol"]["task_identity_at_inference"] is False
    assert decoded["runs"][1]["method"] == "replay"

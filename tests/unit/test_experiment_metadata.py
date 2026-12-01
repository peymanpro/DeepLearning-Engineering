"""Tests for structured experiment metadata and split provenance."""

import pytest

torch = pytest.importorskip("torch")

from deep_learning_engineering.experiments.metadata import (  # noqa: E402
    capture_experiment_metadata,
)


def test_metadata_captures_runtime_configuration_and_split_fingerprint() -> None:
    metadata = capture_experiment_metadata(
        seed=17,
        device="cpu",
        dataset_fingerprint="dataset-sha256",
        split_strategy="stratified",
        train_indices=[0, 1, 2, 4],
        validation_indices=[3, 5],
        config={"batch_size": 16, "learning_rate": 0.001},
        code_revision="abc123",
    )

    assert metadata["schema_version"] == 1
    assert metadata["project"]["version"]
    assert metadata["project"]["code_revision"] == "abc123"
    assert metadata["reproducibility"]["seed"] == 17
    assert metadata["dataset"]["fingerprint"] == "dataset-sha256"
    assert metadata["dataset"]["split"]["train_samples"] == 4
    assert metadata["dataset"]["split"]["validation_samples"] == 2
    assert len(metadata["dataset"]["split"]["indices_sha256"]) == 64
    assert metadata["runtime"]["torch"] == torch.__version__
    assert metadata["configuration"]["batch_size"] == 16


def test_metadata_split_fingerprint_is_order_sensitive_and_reproducible() -> None:
    common = {
        "seed": 3,
        "split_strategy": "random",
        "validation_indices": [8, 9],
    }
    first = capture_experiment_metadata(train_indices=[0, 1, 2], **common)
    same = capture_experiment_metadata(train_indices=[0, 1, 2], **common)
    changed = capture_experiment_metadata(train_indices=[2, 1, 0], **common)

    fingerprint = first["dataset"]["split"]["indices_sha256"]
    assert fingerprint == same["dataset"]["split"]["indices_sha256"]
    assert fingerprint != changed["dataset"]["split"]["indices_sha256"]


def test_metadata_rejects_invalid_seeds_splits_and_configuration() -> None:
    with pytest.raises(ValueError, match="seed"):
        capture_experiment_metadata(seed=-1)
    with pytest.raises(ValueError, match="disjoint"):
        capture_experiment_metadata(
            seed=1,
            train_indices=[1, 2],
            validation_indices=[2, 3],
        )
    with pytest.raises(ValueError, match="together"):
        capture_experiment_metadata(seed=1, train_indices=[1])
    with pytest.raises(ValueError, match="JSON-compatible"):
        capture_experiment_metadata(seed=1, config={"not-json": object()})


def test_metadata_accepts_numpy_integer_split_indices() -> None:
    np = pytest.importorskip("numpy")
    metadata = capture_experiment_metadata(
        seed=7,
        train_indices=np.array([0, 1, 2], dtype=np.int64),
        validation_indices=np.array([3], dtype=np.int64),
    )

    assert metadata["dataset"]["split"]["train_samples"] == 3

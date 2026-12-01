"""Tests for validated data contracts and deterministic splitting."""

import pytest

torch = pytest.importorskip("torch")

from deep_learning_engineering.data import (  # noqa: E402
    TensorClassificationDataset,
    create_classification_loaders,
)


def make_dataset(samples: int = 20) -> TensorClassificationDataset:
    features = torch.arange(samples * 2, dtype=torch.float32).reshape(samples, 2)
    targets = (torch.arange(samples) % 2).long()
    return TensorClassificationDataset(features, targets)


def test_dataset_rejects_mismatched_sample_counts() -> None:
    with pytest.raises(ValueError, match="same number of samples"):
        TensorClassificationDataset(torch.zeros(5, 2), torch.zeros(4, dtype=torch.long))


def test_dataset_rejects_non_finite_features() -> None:
    features = torch.tensor([[1.0, 2.0], [float("nan"), 3.0]])
    targets = torch.tensor([0, 1], dtype=torch.long)
    with pytest.raises(ValueError, match="finite"):
        TensorClassificationDataset(features, targets)


def test_dataset_rejects_non_cpu_tensors_when_cuda_is_available() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available in this test environment")
    with pytest.raises(ValueError, match="CPU"):
        TensorClassificationDataset(
            torch.ones(3, 2, device="cuda"),
            torch.tensor([0, 1, 0], dtype=torch.long),
        )


def test_train_validation_split_is_disjoint_and_reproducible() -> None:
    dataset = make_dataset()
    first = create_classification_loaders(dataset, batch_size=4, seed=19)
    second = create_classification_loaders(dataset, batch_size=4, seed=19)

    first_train = set(first.train_indices)
    first_validation = set(first.validation_indices)
    second_train = set(second.train_indices)
    second_validation = set(second.validation_indices)

    assert first_train.isdisjoint(first_validation)
    assert first_train == second_train
    assert first_validation == second_validation
    assert first.train_samples + first.validation_samples == len(dataset)
    assert first.validation_samples == 4


def test_loader_rejects_invalid_validation_fraction() -> None:
    with pytest.raises(ValueError, match="validation_fraction"):
        create_classification_loaders(make_dataset(), batch_size=4, validation_fraction=1.0)


def test_dataset_owns_a_snapshot_of_input_tensors() -> None:
    features = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    targets = torch.tensor([0, 1], dtype=torch.long)
    dataset = TensorClassificationDataset(features, targets)

    features.add_(100.0)
    targets.add_(1)

    assert torch.equal(dataset.features, torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
    assert torch.equal(dataset.targets, torch.tensor([0, 1], dtype=torch.long))


def test_dataset_allows_a_single_sample_partition() -> None:
    dataset = TensorClassificationDataset(
        torch.tensor([[2.5, -1.0]], dtype=torch.float32),
        torch.tensor([1], dtype=torch.long),
    )

    assert len(dataset) == 1
    features, target = dataset[0]
    assert torch.equal(features, torch.tensor([2.5, -1.0]))
    assert target.item() == 1

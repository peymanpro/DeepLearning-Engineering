"""Deterministic dataset partition and DataLoader construction."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader, Dataset, random_split


@dataclass(frozen=True, slots=True)
class DataLoaders:
    """Train/validation loaders and an optional final test loader with provenance indices."""

    train: DataLoader[tuple[torch.Tensor, torch.Tensor]]
    validation: DataLoader[tuple[torch.Tensor, torch.Tensor]]
    train_samples: int
    validation_samples: int
    train_indices: tuple[int, ...]
    validation_indices: tuple[int, ...]
    test: DataLoader[tuple[torch.Tensor, torch.Tensor]] | None = None
    test_samples: int = 0
    test_indices: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.test_samples < 0:
            raise ValueError("test_samples must be non-negative")
        if self.test is None and (self.test_samples != 0 or self.test_indices):
            raise ValueError("test metadata cannot be supplied without a test loader")
        if self.test is not None and self.test_samples != len(self.test_indices):
            raise ValueError("test_samples must match the number of test indices")


def create_classification_loaders(
    dataset: Dataset[tuple[torch.Tensor, torch.Tensor]],
    *,
    batch_size: int,
    validation_fraction: float = 0.2,
    seed: int = 42,
    num_workers: int = 0,
) -> DataLoaders:
    """Create deterministic, disjoint loaders for a map-style classification dataset.

    The split and training shuffle use separate seeded generators. CPU-resident
    datasets are recommended; device transfer belongs in the training loop.
    """

    if batch_size < 1:
        raise ValueError("batch_size must be greater than zero")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between zero and one")
    if seed < 0:
        raise ValueError("seed must be non-negative")
    if num_workers < 0:
        raise ValueError("num_workers must be non-negative")
    sample_count = len(dataset)  # type: ignore[arg-type]
    if sample_count < 2:
        raise ValueError("at least two samples are required to create a split")

    validation_count = min(max(round(sample_count * validation_fraction), 1), sample_count - 1)
    train_count = sample_count - validation_count
    split_generator = torch.Generator().manual_seed(seed)
    train_subset, validation_subset = random_split(
        dataset,
        [train_count, validation_count],
        generator=split_generator,
    )
    shuffle_generator = torch.Generator().manual_seed(seed + 1)

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        generator=shuffle_generator,
        num_workers=num_workers,
        drop_last=False,
    )
    validation_loader = DataLoader(
        validation_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
    )
    return DataLoaders(
        train=train_loader,
        validation=validation_loader,
        train_samples=train_count,
        validation_samples=validation_count,
        train_indices=tuple(train_subset.indices),
        validation_indices=tuple(validation_subset.indices),
    )

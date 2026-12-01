"""Leakage-aware index splitting strategies for supervised datasets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, train_test_split

SplitStrategy = Literal["random", "stratified", "group", "chronological"]


@dataclass(frozen=True, slots=True)
class DatasetSplit:
    """Immutable row-index partitions for one train/validation split."""

    train_indices: tuple[int, ...]
    validation_indices: tuple[int, ...]
    strategy: SplitStrategy

    @property
    def train_samples(self) -> int:
        return len(self.train_indices)

    @property
    def validation_samples(self) -> int:
        return len(self.validation_indices)


def _as_aligned_vector(name: str, values: object, sample_count: int) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1 or len(array) != sample_count:
        raise ValueError(f"{name} must be a one-dimensional array with {sample_count} values")
    return array


def split_indices(
    sample_count: int,
    *,
    validation_fraction: float = 0.2,
    strategy: SplitStrategy = "stratified",
    seed: int = 42,
    labels: object | None = None,
    groups: object | None = None,
    order: object | None = None,
) -> DatasetSplit:
    """Create deterministic, disjoint train/validation row indices.

    Supported strategies:
    - random: shuffled random rows.
    - stratified: shuffled rows preserving class proportions.
    - group: hold out entire groups; validation size is based on group count.
    - chronological: reserve the latest observations by the supplied order key.

    Group and chronological splits are mutually exclusive. This helper does not
    implement nested validation, cross-validation, or a final untouched test set.
    """

    if sample_count < 2:
        raise ValueError("sample_count must be at least two")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between zero and one")
    if seed < 0:
        raise ValueError("seed must be non-negative")
    if strategy not in ("random", "stratified", "group", "chronological"):
        raise ValueError(f"unsupported split strategy: {strategy}")
    if strategy != "stratified" and labels is not None:
        raise ValueError("labels can only be supplied for a stratified split")
    if strategy != "group" and groups is not None:
        raise ValueError("groups can only be supplied for a group split")
    if strategy != "chronological" and order is not None:
        raise ValueError("order can only be supplied for a chronological split")

    indices = np.arange(sample_count, dtype=np.int64)
    if strategy == "random":
        train, validation = train_test_split(
            indices,
            test_size=validation_fraction,
            random_state=seed,
            shuffle=True,
        )
        train = np.sort(train)
        validation = np.sort(validation)
    elif strategy == "stratified":
        if labels is None:
            raise ValueError("labels are required for a stratified split")
        label_values = _as_aligned_vector("labels", labels, sample_count)
        train, validation = train_test_split(
            indices,
            test_size=validation_fraction,
            random_state=seed,
            shuffle=True,
            stratify=label_values,
        )
        train = np.sort(train)
        validation = np.sort(validation)
    elif strategy == "group":
        if groups is None:
            raise ValueError("groups are required for a group split")
        if order is not None:
            raise ValueError("order cannot be supplied for a group split")
        group_values = _as_aligned_vector("groups", groups, sample_count)
        if bool(np.asarray(group_values != group_values).any()):
            raise ValueError("groups must not contain missing values")
        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=validation_fraction,
            random_state=seed,
        )
        train, validation = next(splitter.split(indices, groups=group_values))
        train = np.sort(train)
        validation = np.sort(validation)
    else:
        if order is None:
            raise ValueError("order is required for a chronological split")
        if groups is not None:
            raise ValueError("groups cannot be supplied for a chronological split")
        order_values = _as_aligned_vector("order", order, sample_count)
        if bool(np.asarray(order_values != order_values).any()):
            raise ValueError("order must not contain missing values")
        ordered_indices = np.argsort(order_values, kind="stable")
        validation_count = min(
            max(int(np.ceil(sample_count * validation_fraction)), 1),
            sample_count - 1,
        )
        split_position = sample_count - validation_count
        while (
            split_position > 0
            and order_values[ordered_indices[split_position - 1]]
            == order_values[ordered_indices[split_position]]
        ):
            split_position -= 1
        if split_position == 0:
            raise ValueError(
                "chronological split cannot keep equal order values in one partition"
            )
        train = ordered_indices[:split_position]
        validation = ordered_indices[split_position:]

    train_tuple = tuple(int(index) for index in train)
    validation_tuple = tuple(int(index) for index in validation)
    train_set = set(train_tuple)
    validation_set = set(validation_tuple)
    if not train_tuple or not validation_tuple:
        raise RuntimeError("split strategy produced an empty partition")
    if train_set.intersection(validation_set):
        raise RuntimeError("split strategy produced overlapping partitions")
    if train_set.union(validation_set) != set(range(sample_count)):
        raise RuntimeError("split strategy did not partition every source row")

    return DatasetSplit(
        train_indices=train_tuple,
        validation_indices=validation_tuple,
        strategy=strategy,
    )


@dataclass(frozen=True, slots=True)
class DatasetPartitions:
    """Immutable train/validation/test row-index partitions."""

    train_indices: tuple[int, ...]
    validation_indices: tuple[int, ...]
    test_indices: tuple[int, ...]
    strategy: SplitStrategy

    @property
    def train_samples(self) -> int:
        return len(self.train_indices)

    @property
    def validation_samples(self) -> int:
        return len(self.validation_indices)

    @property
    def test_samples(self) -> int:
        return len(self.test_indices)


def split_train_validation_test_indices(
    sample_count: int,
    *,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
    strategy: SplitStrategy = "stratified",
    seed: int = 42,
    labels: object | None = None,
    groups: object | None = None,
    order: object | None = None,
) -> DatasetPartitions:
    """Create disjoint train, validation, and final test partitions.

    Fractions are measured against the full dataset. Random and stratified
    strategies use exact row counts (rounded up for validation and test).
    Group-aware splits hold out whole groups, so row fractions can vary when
    group sizes are unequal. Chronological splits reserve the latest rows for
    the final test partition and the preceding rows for validation.

    Stratification is performed at both split stages. Every class must have
    enough examples to be represented in all three partitions; scikit-learn's
    stratification constraints are surfaced as a ValueError when that is not
    possible. This helper does not replace domain-specific leakage checks.
    """

    if sample_count < 3:
        raise ValueError("sample_count must be at least three")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between zero and one")
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be between zero and one")
    if validation_fraction + test_fraction >= 1.0:
        raise ValueError("validation_fraction + test_fraction must be less than one")
    if seed < 0:
        raise ValueError("seed must be non-negative")
    if strategy not in ("random", "stratified", "group", "chronological"):
        raise ValueError(f"unsupported split strategy: {strategy}")
    if strategy != "stratified" and labels is not None:
        raise ValueError("labels can only be supplied for a stratified split")
    if strategy != "group" and groups is not None:
        raise ValueError("groups can only be supplied for a group split")
    if strategy != "chronological" and order is not None:
        raise ValueError("order can only be supplied for a chronological split")

    validation_count = max(int(np.ceil(sample_count * validation_fraction)), 1)
    test_count = max(int(np.ceil(sample_count * test_fraction)), 1)
    train_count = sample_count - validation_count - test_count
    if train_count < 1:
        raise ValueError(
            "fractions and sample_count must leave at least one training sample"
        )

    indices = np.arange(sample_count, dtype=np.int64)
    if strategy in ("random", "stratified"):
        label_values: np.ndarray | None = None
        if strategy == "stratified":
            if labels is None:
                raise ValueError("labels are required for a stratified split")
            label_values = _as_aligned_vector("labels", labels, sample_count)
        elif labels is not None:
            raise ValueError("labels can only be supplied for a stratified split")

        try:
            train_validation, test = train_test_split(
                indices,
                test_size=test_count,
                random_state=seed,
                shuffle=True,
                stratify=label_values,
            )
            train, validation = train_test_split(
                train_validation,
                test_size=validation_count,
                random_state=seed + 1,
                shuffle=True,
                stratify=label_values[train_validation] if label_values is not None else None,
            )
        except ValueError as error:
            if label_values is not None:
                raise ValueError(
                    "unable to create stratified train/validation/test partitions; "
                    "each class needs sufficient samples in all three partitions"
                ) from error
            raise

        train = np.sort(train)
        validation = np.sort(validation)
        test = np.sort(test)
    elif strategy == "group":
        if groups is None:
            raise ValueError("groups are required for a group split")
        if order is not None:
            raise ValueError("order cannot be supplied for a group split")
        group_values = _as_aligned_vector("groups", groups, sample_count)
        if bool(np.asarray(group_values != group_values).any()):
            raise ValueError("groups must not contain missing values")
        unique_group_count = len(set(group_values.tolist()))
        if unique_group_count < 3:
            raise ValueError("group split requires at least three distinct groups")

        test_splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=test_fraction,
            random_state=seed,
        )
        train_validation, test = next(test_splitter.split(indices, groups=group_values))
        validation_ratio = validation_fraction / (1.0 - test_fraction)
        validation_splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=validation_ratio,
            random_state=seed + 1,
        )
        train_relative, validation_relative = next(
            validation_splitter.split(
                train_validation,
                groups=group_values[train_validation],
            )
        )
        train = np.sort(train_validation[train_relative])
        validation = np.sort(train_validation[validation_relative])
        test = np.sort(test)
    else:
        if order is None:
            raise ValueError("order is required for a chronological split")
        if groups is not None:
            raise ValueError("groups cannot be supplied for a chronological split")
        order_values = _as_aligned_vector("order", order, sample_count)
        if bool(np.asarray(order_values != order_values).any()):
            raise ValueError("order must not contain missing values")
        ordered_indices = np.argsort(order_values, kind="stable")
        sorted_order = order_values[ordered_indices]
        train_boundary = train_count

        # Do not place observations with the same time/order key on opposite
        # sides of a partition boundary. This may change realized row counts.
        while (
            train_boundary > 0
            and sorted_order[train_boundary - 1] == sorted_order[train_boundary]
        ):
            train_boundary -= 1
        validation_boundary = train_boundary + validation_count
        while (
            validation_boundary < sample_count
            and sorted_order[validation_boundary - 1] == sorted_order[validation_boundary]
        ):
            validation_boundary += 1
        if train_boundary == 0 or validation_boundary >= sample_count:
            raise ValueError(
                "chronological split cannot keep equal order values in three non-empty partitions"
            )
        train = ordered_indices[:train_boundary]
        validation = ordered_indices[train_boundary:validation_boundary]
        test = ordered_indices[validation_boundary:]

    train_tuple = tuple(int(index) for index in train)
    validation_tuple = tuple(int(index) for index in validation)
    test_tuple = tuple(int(index) for index in test)
    partitions = (train_tuple, validation_tuple, test_tuple)
    partition_sets = tuple(set(partition) for partition in partitions)

    if any(not partition for partition in partitions):
        raise RuntimeError("split strategy produced an empty partition")
    if (
        partition_sets[0].intersection(partition_sets[1])
        or partition_sets[0].intersection(partition_sets[2])
        or partition_sets[1].intersection(partition_sets[2])
    ):
        raise RuntimeError("split strategy produced overlapping partitions")
    if partition_sets[0].union(partition_sets[1], partition_sets[2]) != set(
        range(sample_count)
    ):
        raise RuntimeError("split strategy did not partition every source row")

    return DatasetPartitions(
        train_indices=train_tuple,
        validation_indices=validation_tuple,
        test_indices=test_tuple,
        strategy=strategy,
    )

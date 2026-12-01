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
        train = ordered_indices[:-validation_count]
        validation = ordered_indices[-validation_count:]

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

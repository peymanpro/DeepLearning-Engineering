"""Tests for deterministic and leakage-aware dataset splits."""

import numpy as np
import pytest

pytest.importorskip("sklearn")

from deep_learning_engineering.data.splitting import split_indices


def test_stratified_split_is_disjoint_complete_and_preserves_class_balance() -> None:
    labels = np.repeat(np.array([0, 1, 2]), 40)
    split = split_indices(
        len(labels),
        validation_fraction=0.25,
        strategy="stratified",
        seed=17,
        labels=labels,
    )
    train_labels = labels[list(split.train_indices)]
    validation_labels = labels[list(split.validation_indices)]

    assert set(split.train_indices).isdisjoint(split.validation_indices)
    assert set(split.train_indices).union(split.validation_indices) == set(range(len(labels)))
    assert np.bincount(train_labels).tolist() == [30, 30, 30]
    assert np.bincount(validation_labels).tolist() == [10, 10, 10]


def test_group_split_never_places_a_group_in_both_partitions() -> None:
    groups = np.repeat(np.arange(20), 5)
    split = split_indices(
        len(groups),
        validation_fraction=0.25,
        strategy="group",
        seed=11,
        groups=groups,
    )

    train_groups = set(groups[list(split.train_indices)])
    validation_groups = set(groups[list(split.validation_indices)])
    assert train_groups.isdisjoint(validation_groups)
    assert len(validation_groups) == 5


def test_chronological_split_reserves_the_latest_observations() -> None:
    order = np.array([4, 1, 7, 0, 6, 2, 5, 3, 9, 8])
    split = split_indices(
        len(order),
        validation_fraction=0.3,
        strategy="chronological",
        order=order,
    )

    train_order = order[list(split.train_indices)]
    validation_order = order[list(split.validation_indices)]
    assert train_order.tolist() == [0, 1, 2, 3, 4, 5, 6]
    assert validation_order.tolist() == [7, 8, 9]
    assert train_order.max() < validation_order.min()


def test_split_requires_strategy_specific_metadata() -> None:
    with pytest.raises(ValueError, match="labels are required"):
        split_indices(10, strategy="stratified")
    with pytest.raises(ValueError, match="groups are required"):
        split_indices(10, strategy="group")
    with pytest.raises(ValueError, match="order is required"):
        split_indices(10, strategy="chronological")


def test_split_rejects_misaligned_group_metadata() -> None:
    with pytest.raises(ValueError, match="one-dimensional array"):
        split_indices(10, strategy="group", groups=[1, 2, 3])



def test_split_rejects_metadata_for_the_wrong_strategy() -> None:
    with pytest.raises(ValueError, match="groups can only"):
        split_indices(10, strategy="random", groups=np.arange(10))
    with pytest.raises(ValueError, match="order can only"):
        split_indices(10, strategy="random", order=np.arange(10))
    with pytest.raises(ValueError, match="labels can only"):
        split_indices(10, strategy="random", labels=np.arange(10))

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


def test_three_way_stratified_split_is_disjoint_complete_and_balanced() -> None:
    from deep_learning_engineering.data import split_train_validation_test_indices

    labels = np.repeat(np.array([0, 1, 2]), 60)
    split = split_train_validation_test_indices(
        len(labels),
        validation_fraction=0.2,
        test_fraction=0.2,
        strategy="stratified",
        seed=17,
        labels=labels,
    )
    train_labels = labels[list(split.train_indices)]
    validation_labels = labels[list(split.validation_indices)]
    test_labels = labels[list(split.test_indices)]

    assert (split.train_samples, split.validation_samples, split.test_samples) == (
        108,
        36,
        36,
    )
    assert set(split.train_indices).isdisjoint(split.validation_indices)
    assert set(split.train_indices).isdisjoint(split.test_indices)
    assert set(split.validation_indices).isdisjoint(split.test_indices)
    assert (
        set(split.train_indices)
        | set(split.validation_indices)
        | set(split.test_indices)
    ) == set(range(len(labels)))
    assert np.bincount(train_labels).tolist() == [36, 36, 36]
    assert np.bincount(validation_labels).tolist() == [12, 12, 12]
    assert np.bincount(test_labels).tolist() == [12, 12, 12]


def test_three_way_group_split_never_leaks_groups_between_partitions() -> None:
    from deep_learning_engineering.data import split_train_validation_test_indices

    groups = np.repeat(np.arange(30), 4)
    split = split_train_validation_test_indices(
        len(groups),
        validation_fraction=0.2,
        test_fraction=0.2,
        strategy="group",
        seed=11,
        groups=groups,
    )
    partitions = [
        set(groups[list(split.train_indices)]),
        set(groups[list(split.validation_indices)]),
        set(groups[list(split.test_indices)]),
    ]

    assert partitions[0].isdisjoint(partitions[1])
    assert partitions[0].isdisjoint(partitions[2])
    assert partitions[1].isdisjoint(partitions[2])
    assert len(set.union(*partitions)) == 30


def test_three_way_chronological_split_reserves_validation_then_final_test() -> None:
    from deep_learning_engineering.data import split_train_validation_test_indices

    order = np.array([4, 1, 7, 0, 6, 2, 5, 3, 9, 8, 12, 10, 11, 13, 14, 15, 16, 17, 18, 19])
    split = split_train_validation_test_indices(
        len(order),
        validation_fraction=0.2,
        test_fraction=0.2,
        strategy="chronological",
        order=order,
    )
    train_order = order[list(split.train_indices)]
    validation_order = order[list(split.validation_indices)]
    test_order = order[list(split.test_indices)]

    assert train_order.max() < validation_order.min()
    assert validation_order.max() < test_order.min()
    assert test_order.tolist() == [16, 17, 18, 19]


def test_three_way_split_rejects_impossible_fractions_and_too_few_samples() -> None:
    from deep_learning_engineering.data import split_train_validation_test_indices

    with pytest.raises(ValueError, match="less than one"):
        split_train_validation_test_indices(
            20,
            validation_fraction=0.6,
            test_fraction=0.4,
            strategy="random",
        )
    with pytest.raises(ValueError, match="at least three"):
        split_train_validation_test_indices(
            2,
            validation_fraction=0.2,
            test_fraction=0.2,
            strategy="random",
        )


def test_chronological_two_way_split_keeps_equal_order_values_together() -> None:
    order = np.array([4, 1, 7, 0, 6, 2, 5, 3, 9, 8, 8, 9])
    split = split_indices(
        len(order),
        validation_fraction=0.25,
        strategy="chronological",
        order=order,
    )
    train_order = order[list(split.train_indices)]
    validation_order = order[list(split.validation_indices)]

    assert train_order.max() < validation_order.min()
    assert len(validation_order) >= 3


def test_chronological_three_way_split_keeps_equal_order_values_together() -> None:
    from deep_learning_engineering.data import split_train_validation_test_indices

    order = np.array(
        [3, 0, 2, 1, 0, 2, 1, 3, 0, 2, 1, 3, 2, 1, 3, 0, 2, 3, 1, 0]
    )
    split = split_train_validation_test_indices(
        len(order),
        validation_fraction=0.2,
        test_fraction=0.2,
        strategy="chronological",
        order=order,
    )
    train_order = order[list(split.train_indices)]
    validation_order = order[list(split.validation_indices)]
    test_order = order[list(split.test_indices)]

    assert train_order.max() < validation_order.min()
    assert validation_order.max() < test_order.min()
    assert len(test_order) >= 5

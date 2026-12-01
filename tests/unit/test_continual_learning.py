"""Tests for continual-learning metrics and replay memory."""

import pytest

torch = pytest.importorskip("torch")

from deep_learning_engineering.continual_learning import (  # noqa: E402
    ReservoirReplayBuffer,
    average_forgetting,
    backward_transfer,
    forward_transfer,
)


def test_continual_learning_metrics() -> None:
    results = [
        [0.80, 0.20, 0.15],
        [0.65, 0.75, 0.25],
        [0.60, 0.70, 0.82],
    ]

    assert backward_transfer(results) == pytest.approx(-0.125)
    assert average_forgetting(results) == pytest.approx(0.125)
    assert forward_transfer(results, [0.10, 0.10, 0.10]) == pytest.approx(0.125)


def test_metrics_reject_non_square_matrices() -> None:
    with pytest.raises(ValueError, match="square"):
        backward_transfer([[0.5, 0.2], [0.4]])


def test_reservoir_respects_capacity_and_preserves_feature_target_pairs() -> None:
    buffer = ReservoirReplayBuffer(capacity=7, seed=13)
    features = torch.arange(80, dtype=torch.float32).reshape(20, 4)
    targets = torch.arange(20, dtype=torch.long)
    buffer.add_batch(features, targets)

    sampled_features, sampled_targets = buffer.sample(7)
    assert len(buffer) == 7
    assert buffer.seen_samples == 20
    assert sampled_features.shape == (7, 4)
    assert torch.equal(sampled_features[:, 0] / 4, sampled_targets.float())


def test_reservoir_state_restores_sampling_sequence() -> None:
    first = ReservoirReplayBuffer(capacity=5, seed=5)
    features = torch.arange(40, dtype=torch.float32).reshape(10, 4)
    targets = torch.arange(10, dtype=torch.long)
    first.add_batch(features, targets)
    state = first.state_dict()
    second = ReservoirReplayBuffer(capacity=5, seed=999)
    second.load_state_dict(state)

    first_features, first_targets = first.sample(3)
    second_features, second_targets = second.sample(3)
    assert torch.equal(first_features, second_features)
    assert torch.equal(first_targets, second_targets)


def test_reservoir_rejects_mismatched_batch_sizes() -> None:
    buffer = ReservoirReplayBuffer(capacity=4)
    with pytest.raises(ValueError, match="same number of samples"):
        buffer.add_batch(torch.ones(3, 2), torch.ones(2, dtype=torch.long))

"""Tests for continual-learning metrics, replay, and EWC."""

import pytest

torch = pytest.importorskip("torch")

from deep_learning_engineering.continual_learning import (  # noqa: E402
    DiagonalEWC,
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


def test_ewc_penalty_is_zero_at_reference_and_regularizes_parameter_drift() -> None:
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(101)
    features = torch.randn(24, 3)
    targets = (features[:, 0] > 0).long()
    loader = DataLoader(TensorDataset(features, targets), batch_size=6)
    model = torch.nn.Sequential(torch.nn.Linear(3, 8), torch.nn.Tanh(), torch.nn.Linear(8, 2))
    model.train()
    ewc = DiagonalEWC.estimate(
        model,
        loader,
        torch.nn.CrossEntropyLoss(),
        strength=25.0,
        max_samples=12,
    )

    assert model.training
    initial_penalty = ewc.penalty(model)
    assert initial_penalty.item() == pytest.approx(0.0, abs=1e-10)

    with torch.no_grad():
        next(model.parameters()).add_(0.25)

    penalty = ewc.penalty(model)
    assert penalty.item() > 0.0
    penalty.backward()
    assert any(
        parameter.grad is not None and bool((parameter.grad != 0).any())
        for parameter in model.parameters()
    )


def test_ewc_state_round_trip_preserves_penalty(tmp_path) -> None:
    from torch.utils.data import DataLoader, TensorDataset

    features = torch.randn(10, 2)
    targets = (features[:, 0] > 0).long()
    loader = DataLoader(TensorDataset(features, targets), batch_size=5)
    model = torch.nn.Linear(2, 2)
    ewc = DiagonalEWC.estimate(model, loader, torch.nn.CrossEntropyLoss())
    from deep_learning_engineering.training import load_checkpoint, save_checkpoint

    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    checkpoint_path = tmp_path / "ewc-state-test.pt"
    save_checkpoint(
        checkpoint_path,
        model=model,
        optimizer=optimizer,
        epoch=1,
        metadata={"ewc": ewc.state_dict()},
    )
    restored_model = torch.nn.Linear(2, 2)
    restored_optimizer = torch.optim.SGD(restored_model.parameters(), lr=0.01)
    loaded = load_checkpoint(
        checkpoint_path,
        model=restored_model,
        optimizer=restored_optimizer,
    )
    restored = DiagonalEWC.from_state_dict(loaded.metadata["ewc"])

    assert restored.strength == ewc.strength
    assert restored.penalty(restored_model).item() == pytest.approx(ewc.penalty(model).item())


def test_ewc_loss_composes_with_trainer_callable() -> None:
    from torch.utils.data import DataLoader, TensorDataset

    from deep_learning_engineering.training import Trainer

    features = torch.randn(32, 2)
    targets = (features[:, 0] > 0).long()
    loader = DataLoader(TensorDataset(features, targets), batch_size=8)
    model = torch.nn.Linear(2, 2)
    ewc = DiagonalEWC.estimate(
        model,
        loader,
        torch.nn.CrossEntropyLoss(),
        max_samples=8,
    )
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    trainer = Trainer(
        model,
        optimizer,
        criterion,
        training_loss_fn=lambda logits, labels: criterion(logits, labels) + ewc.penalty(model),
    )
    metrics = trainer.train_epoch(loader)
    validation_metrics = trainer.evaluate(loader)

    assert metrics.samples == 32
    assert metrics.loss > 0.0
    with torch.inference_mode():
        expected_validation_loss = criterion(model(features), targets).item()
    assert validation_metrics.loss == pytest.approx(expected_validation_loss)


def test_ewc_rejects_empty_data_loader() -> None:
    from torch.utils.data import DataLoader, TensorDataset

    loader = DataLoader(TensorDataset(torch.empty(0, 2), torch.empty(0, dtype=torch.long)))
    with pytest.raises(ValueError, match="no samples"):
        DiagonalEWC.estimate(
            torch.nn.Linear(2, 2),
            loader,
            torch.nn.CrossEntropyLoss(),
        )


def test_ewc_estimation_restores_each_submodule_training_mode() -> None:
    from torch.utils.data import DataLoader, TensorDataset

    features = torch.randn(12, 2)
    targets = (features[:, 0] > 0).long()
    loader = DataLoader(TensorDataset(features, targets), batch_size=4)
    model = torch.nn.Sequential(
        torch.nn.Linear(2, 4),
        torch.nn.Dropout(p=0.5),
        torch.nn.Linear(4, 2),
    )
    model.train()
    model[1].eval()
    before = tuple(module.training for module in model.modules())

    DiagonalEWC.estimate(model, loader, torch.nn.CrossEntropyLoss(), max_samples=8)

    after = tuple(module.training for module in model.modules())
    assert after == before

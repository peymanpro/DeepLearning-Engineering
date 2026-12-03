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


def test_reservoir_supports_named_inputs_and_restores_sampling_state() -> None:
    buffer = ReservoirReplayBuffer(capacity=10, seed=31)
    targets = torch.arange(10, dtype=torch.long)
    sequences = torch.randn(10, 5, 3)
    sequences[:, 0, 0] = targets.to(torch.float32)
    lengths = torch.tensor([1, 2, 3, 4, 5, 2, 3, 4, 5, 1], dtype=torch.long)

    buffer.add_batch({"sequences": sequences, "lengths": lengths}, targets)
    restored = ReservoirReplayBuffer(capacity=10, seed=999)
    restored.load_state_dict(buffer.state_dict())

    sampled_inputs, sampled_targets = buffer.sample(7)
    restored_inputs, restored_targets = restored.sample(7)

    assert isinstance(sampled_inputs, dict)
    assert torch.equal(sampled_inputs["sequences"], restored_inputs["sequences"])
    assert torch.equal(sampled_inputs["lengths"], restored_inputs["lengths"])
    assert torch.equal(sampled_targets, restored_targets)
    assert torch.equal(
        sampled_inputs["sequences"][:, 0, 0].to(torch.long),
        sampled_targets,
    )


def test_reservoir_loads_legacy_tensor_only_state() -> None:
    original = ReservoirReplayBuffer(capacity=5, seed=17)
    features = torch.arange(40, dtype=torch.float32).reshape(10, 4)
    targets = torch.arange(10, dtype=torch.long)
    original.add_batch(features, targets)
    legacy_state = original.state_dict()
    legacy_state["state_version"] = 1

    restored = ReservoirReplayBuffer(capacity=5, seed=999)
    restored.load_state_dict(legacy_state)

    original_features, original_targets = original.sample(3)
    restored_features, restored_targets = restored.sample(3)
    assert torch.equal(original_features, restored_features)
    assert torch.equal(original_targets, restored_targets)


def test_reservoir_rejects_named_input_schema_changes() -> None:
    buffer = ReservoirReplayBuffer(capacity=4)
    sequences = torch.zeros(3, 5, 2)
    lengths = torch.tensor([3, 4, 5], dtype=torch.long)
    targets = torch.tensor([0, 1, 0], dtype=torch.long)
    buffer.add_batch({"sequences": sequences, "lengths": lengths}, targets)

    with pytest.raises(ValueError, match="feature structure"):
        buffer.add_batch({"sequences": sequences}, targets)

    with pytest.raises(ValueError, match="same batch size"):
        buffer.add_batch(
            {"sequences": sequences, "lengths": torch.tensor([2, 3])},
            targets,
        )


def test_ewc_estimates_fisher_from_named_sequence_inputs() -> None:
    from torch.utils.data import DataLoader

    from deep_learning_engineering.continual_learning import DiagonalEWC
    from deep_learning_engineering.models import RecurrentSequenceClassifier

    torch.manual_seed(401)
    sequences = torch.randn(9, 5, 2)
    lengths = torch.tensor([2, 3, 4, 5, 2, 4, 3, 5, 2], dtype=torch.long)
    for index, length in enumerate(lengths.tolist()):
        sequences[index, length:] = 0.0
    targets = (sequences.sum(dim=(1, 2)) > 0.0).to(torch.long)
    samples = [
        (
            {"sequences": sequences[index], "lengths": lengths[index]},
            targets[index],
        )
        for index in range(len(targets))
    ]
    loader = DataLoader(samples, batch_size=4)
    model = RecurrentSequenceClassifier(
        input_size=2,
        hidden_size=4,
        num_classes=2,
        cell="gru",
        bidirectional=True,
    )
    model.train()

    ewc = DiagonalEWC.estimate(
        model,
        loader,
        torch.nn.CrossEntropyLoss(),
        max_samples=7,
    )

    assert model.training
    assert all(parameter.grad is None for parameter in model.parameters())
    initial_penalty = ewc.penalty(model)
    assert initial_penalty.item() == pytest.approx(0.0, abs=1e-10)

    with torch.no_grad():
        next(model.parameters()).add_(0.1)
    assert ewc.penalty(model).item() > 0.0


def test_named_replay_state_round_trips_through_restricted_checkpoint(tmp_path) -> None:
    from deep_learning_engineering.training import load_checkpoint, save_checkpoint

    targets = torch.tensor([0, 1, 0, 1], dtype=torch.long)
    sequences = torch.randn(4, 5, 2)
    lengths = torch.tensor([2, 4, 3, 5], dtype=torch.long)
    buffer = ReservoirReplayBuffer(capacity=4, seed=23)
    buffer.add_batch({"sequences": sequences, "lengths": lengths}, targets)

    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    checkpoint_path = tmp_path / "named-replay.pt"
    save_checkpoint(
        checkpoint_path,
        model=model,
        optimizer=optimizer,
        epoch=1,
        metadata={"replay": buffer.state_dict()},
    )

    restored_model = torch.nn.Linear(2, 2)
    restored_optimizer = torch.optim.SGD(restored_model.parameters(), lr=0.01)
    checkpoint = load_checkpoint(
        checkpoint_path,
        model=restored_model,
        optimizer=restored_optimizer,
    )
    restored = ReservoirReplayBuffer(capacity=4)
    restored.load_state_dict(checkpoint.metadata["replay"])

    original_inputs, original_targets = buffer.sample(3)
    restored_inputs, restored_targets = restored.sample(3)
    assert isinstance(original_inputs, dict)
    assert isinstance(restored_inputs, dict)
    assert torch.equal(original_inputs["sequences"], restored_inputs["sequences"])
    assert torch.equal(original_inputs["lengths"], restored_inputs["lengths"])
    assert torch.equal(original_targets, restored_targets)

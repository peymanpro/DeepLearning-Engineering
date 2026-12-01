"""Tests for mixed-precision training and scaler checkpoint recovery."""

import pytest

torch = pytest.importorskip("torch")

from deep_learning_engineering.training import Trainer, load_checkpoint, save_checkpoint  # noqa: E402


def make_loader():
    features = torch.randn(32, 4)
    targets = (features[:, 0] + features[:, 1] > 0).long()
    return torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(features, targets),
        batch_size=8,
        shuffle=False,
    )


def test_cpu_bfloat16_autocast_training_produces_finite_metrics() -> None:
    torch.manual_seed(31)
    model = torch.nn.Sequential(torch.nn.Linear(4, 12), torch.nn.GELU(), torch.nn.Linear(12, 2))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    trainer = Trainer(
        model,
        optimizer,
        torch.nn.CrossEntropyLoss(),
        device="cpu",
        precision="bf16",
        grad_clip_norm=1.0,
    )

    metrics = trainer.train_epoch(make_loader())

    assert trainer.scaler is None
    assert metrics.samples == 32
    assert torch.isfinite(torch.tensor(metrics.loss))
    assert metrics.accuracy is not None


def test_fp16_autocast_requires_cuda() -> None:
    model = torch.nn.Linear(4, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    with pytest.raises(ValueError, match="requires a CUDA"):
        Trainer(
            model,
            optimizer,
            torch.nn.CrossEntropyLoss(),
            device="cpu",
            precision="fp16",
        )


def test_gradient_clip_norm_must_be_finite() -> None:
    model = torch.nn.Linear(4, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    with pytest.raises(ValueError, match="finite"):
        Trainer(
            model,
            optimizer,
            torch.nn.CrossEntropyLoss(),
            grad_clip_norm=float("inf"),
        )


def test_checkpoint_round_trip_restores_grad_scaler_state(tmp_path) -> None:
    scaler = torch.amp.GradScaler("cpu")
    model = torch.nn.Linear(4, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    path = tmp_path / "scaler-state.pt"

    save_checkpoint(
        path,
        model=model,
        optimizer=optimizer,
        epoch=4,
        scaler=scaler,
    )

    restored_model = torch.nn.Linear(4, 2)
    restored_optimizer = torch.optim.SGD(restored_model.parameters(), lr=0.01)
    restored_scaler = torch.amp.GradScaler("cpu")
    loaded = load_checkpoint(
        path,
        model=restored_model,
        optimizer=restored_optimizer,
        scaler=restored_scaler,
    )

    assert loaded.epoch == 4
    assert restored_scaler.state_dict() == scaler.state_dict()


def test_checkpoint_rejects_missing_scaler_state(tmp_path) -> None:
    model = torch.nn.Linear(4, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    path = tmp_path / "without-scaler.pt"
    save_checkpoint(path, model=model, optimizer=optimizer, epoch=1)

    restored_model = torch.nn.Linear(4, 2)
    restored_optimizer = torch.optim.SGD(restored_model.parameters(), lr=0.01)
    with pytest.raises(ValueError, match="no scaler state"):
        load_checkpoint(
            path,
            model=restored_model,
            optimizer=restored_optimizer,
            scaler=torch.amp.GradScaler("cpu"),
        )

"""Regression tests for sample-weighted gradient accumulation."""

import pytest

torch = pytest.importorskip("torch")

from deep_learning_engineering.training import Trainer  # noqa: E402


def make_loader(batch_size: int):
    torch.manual_seed(77)
    features = torch.randn(20, 4)
    targets = (features[:, 0] - features[:, 1] > 0).long()
    dataset = torch.utils.data.TensorDataset(features, targets)
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False)


def test_gradient_accumulation_matches_equivalent_large_batches() -> None:
    torch.manual_seed(99)
    base_model = torch.nn.Linear(4, 2)
    accumulated_model = torch.nn.Linear(4, 2)
    accumulated_model.load_state_dict(base_model.state_dict())

    base_optimizer = torch.optim.SGD(base_model.parameters(), lr=0.05)
    accumulated_optimizer = torch.optim.SGD(accumulated_model.parameters(), lr=0.05)
    base = Trainer(
        base_model,
        base_optimizer,
        torch.nn.CrossEntropyLoss(),
        accumulate_grad_batches=1,
    )
    accumulated = Trainer(
        accumulated_model,
        accumulated_optimizer,
        torch.nn.CrossEntropyLoss(),
        accumulate_grad_batches=3,
    )

    base_metrics = base.train_epoch(make_loader(batch_size=9))
    accumulated_metrics = accumulated.train_epoch(make_loader(batch_size=3))

    assert base_metrics.samples == accumulated_metrics.samples == 20
    assert base_metrics.loss == pytest.approx(accumulated_metrics.loss, abs=1e-7)
    for name, parameter in base.model.state_dict().items():
        assert torch.allclose(
            parameter,
            accumulated.model.state_dict()[name],
            atol=1e-6,
            rtol=1e-6,
        )


def test_gradient_accumulation_requires_positive_batch_count() -> None:
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    with pytest.raises(ValueError, match="at least one"):
        Trainer(
            model,
            optimizer,
            torch.nn.CrossEntropyLoss(),
            accumulate_grad_batches=0,
        )

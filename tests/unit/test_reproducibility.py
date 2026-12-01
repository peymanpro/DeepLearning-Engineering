"""Tests for experiment random-seed initialization."""

import random

import pytest

torch = pytest.importorskip("torch")

from deep_learning_engineering.utils import seed_everything  # noqa: E402


def test_seed_everything_repeats_python_and_torch_randomness() -> None:
    seed_everything(71)
    first_python = random.random()
    first_torch = torch.rand(5)

    seed_everything(71)
    second_python = random.random()
    second_torch = torch.rand(5)

    assert first_python == second_python
    assert torch.equal(first_torch, second_torch)


def test_seed_everything_rejects_negative_seed() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        seed_everything(-1)


def test_checkpoint_restores_numpy_python_and_torch_rng_states(tmp_path) -> None:
    numpy = pytest.importorskip("numpy")
    from deep_learning_engineering.training import load_checkpoint, save_checkpoint

    model = torch.nn.Linear(3, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    seed_everything(91)
    path = tmp_path / "rng.pt"
    save_checkpoint(path, model=model, optimizer=optimizer, epoch=0)

    expected_python = random.random()
    expected_numpy = float(numpy.random.random())
    expected_torch = torch.rand(3)
    load_checkpoint(path, model=model, optimizer=optimizer)

    assert random.random() == expected_python
    assert float(numpy.random.random()) == expected_numpy
    assert torch.equal(torch.rand(3), expected_torch)

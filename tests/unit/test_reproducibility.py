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

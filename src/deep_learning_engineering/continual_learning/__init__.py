"""Continual-learning algorithms, memory, and evaluation metrics."""

from deep_learning_engineering.continual_learning.ewc import DiagonalEWC
from deep_learning_engineering.continual_learning.metrics import (
    average_forgetting,
    backward_transfer,
    forward_transfer,
)
from deep_learning_engineering.continual_learning.replay import ReservoirReplayBuffer

__all__ = [
    "DiagonalEWC",
    "ReservoirReplayBuffer",
    "average_forgetting",
    "backward_transfer",
    "forward_transfer",
]

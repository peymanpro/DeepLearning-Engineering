"""Continual-learning algorithms, memory, and evaluation metrics."""

from deep_learning_engineering.continual_learning.ewc import DiagonalEWC
from deep_learning_engineering.continual_learning.metrics import (
    average_forgetting,
    backward_transfer,
    forward_transfer,
)
from deep_learning_engineering.continual_learning.replay import ReservoirReplayBuffer
from deep_learning_engineering.continual_learning.runner import (
    ContinualLearningResult,
    ContinualLearningTask,
    run_task_sequence,
)

__all__ = [
    "ContinualLearningResult",
    "ContinualLearningTask",
    "DiagonalEWC",
    "ReservoirReplayBuffer",
    "average_forgetting",
    "backward_transfer",
    "forward_transfer",
    "run_task_sequence",
]

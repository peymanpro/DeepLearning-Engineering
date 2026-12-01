"""Bounded reservoir-sampling memory for continual-learning examples."""

from __future__ import annotations

import random
from typing import Any

import torch
from torch import Tensor

_STATE_VERSION = 1


class ReservoirReplayBuffer:
    """Fixed-capacity replay memory using Algorithm R reservoir sampling.

    Samples are detached CPU tensor copies. Feature tensors may have arbitrary
    per-sample dimensions (for example tabular rows or images), while targets
    must share a batch dimension with features.
    """

    def __init__(self, capacity: int, *, seed: int = 42) -> None:
        if capacity < 1:
            raise ValueError("capacity must be greater than zero")
        if seed < 0:
            raise ValueError("seed must be non-negative")
        self.capacity = capacity
        self._random = random.Random(seed)
        self._features: list[Tensor] = []
        self._targets: list[Tensor] = []
        self._seen_samples = 0

    def __len__(self) -> int:
        return len(self._features)

    @property
    def seen_samples(self) -> int:
        """Number of stream samples observed, including samples not retained."""

        return self._seen_samples

    def add_batch(self, features: Tensor, targets: Tensor) -> None:
        """Update the reservoir with a batch of CPU tensors."""

        if features.ndim < 2:
            raise ValueError("features must include a batch dimension and sample dimensions")
        if targets.ndim < 1:
            raise ValueError("targets must include a batch dimension")
        if features.shape[0] != targets.shape[0]:
            raise ValueError("features and targets must contain the same number of samples")
        if features.device.type != "cpu" or targets.device.type != "cpu":
            raise ValueError("replay samples must reside on CPU")
        if self._features:
            if (
                features.shape[1:] != self._features[0].shape
                or features.dtype != self._features[0].dtype
            ):
                raise ValueError("feature shape and dtype must remain consistent across batches")
            if (
                targets.shape[1:] != self._targets[0].shape
                or targets.dtype != self._targets[0].dtype
            ):
                raise ValueError("target shape and dtype must remain consistent across batches")

        for feature, target in zip(features, targets, strict=True):
            self._seen_samples += 1
            feature_copy = feature.detach().clone()
            target_copy = target.detach().clone()
            if len(self._features) < self.capacity:
                self._features.append(feature_copy)
                self._targets.append(target_copy)
                continue
            replacement_index = self._random.randrange(self._seen_samples)
            if replacement_index < self.capacity:
                self._features[replacement_index] = feature_copy
                self._targets[replacement_index] = target_copy

    def sample(self, batch_size: int) -> tuple[Tensor, Tensor]:
        """Sample without replacement, returning at most the available count."""

        if batch_size < 1:
            raise ValueError("batch_size must be greater than zero")
        if not self._features:
            raise ValueError("cannot sample from an empty replay buffer")
        sample_count = min(batch_size, len(self._features))
        selected_indices = self._random.sample(range(len(self._features)), sample_count)
        return (
            torch.stack([self._features[index] for index in selected_indices]),
            torch.stack([self._targets[index] for index in selected_indices]),
        )

    def state_dict(self) -> dict[str, Any]:
        """Return a detached state snapshot suitable for trusted checkpoint storage."""

        return {
            "state_version": _STATE_VERSION,
            "capacity": self.capacity,
            "seen_samples": self._seen_samples,
            "features": [sample.clone() for sample in self._features],
            "targets": [target.clone() for target in self._targets],
            "random_state": self._random.getstate(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore a state snapshot created by a buffer with the same capacity."""

        if state.get("state_version") != _STATE_VERSION:
            raise ValueError("unsupported replay-buffer state version")
        if state.get("capacity") != self.capacity:
            raise ValueError("replay-buffer capacity does not match the saved state")
        features = state.get("features")
        targets = state.get("targets")
        seen_samples = state.get("seen_samples")
        if not isinstance(features, list) or not isinstance(targets, list):
            raise ValueError("invalid replay-buffer sample state")
        if len(features) != len(targets) or len(features) > self.capacity:
            raise ValueError("invalid replay-buffer sample counts")
        if not isinstance(seen_samples, int) or seen_samples < len(features):
            raise ValueError("invalid replay-buffer observation count")
        if any(
            not isinstance(sample, Tensor) or sample.device.type != "cpu"
            for sample in features
        ):
            raise ValueError("replay-buffer feature state must contain CPU tensors")
        if any(
            not isinstance(target, Tensor) or target.device.type != "cpu"
            for target in targets
        ):
            raise ValueError("replay-buffer target state must contain CPU tensors")

        self._random.setstate(state["random_state"])
        self._features = [sample.clone() for sample in features]
        self._targets = [target.clone() for target in targets]
        self._seen_samples = seen_samples

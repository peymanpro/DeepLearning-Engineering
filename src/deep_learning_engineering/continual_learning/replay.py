"""Bounded reservoir-sampling memory for continual-learning examples."""

from __future__ import annotations

import random
from collections.abc import Mapping
from typing import Any, cast

import torch
from torch import Tensor

from deep_learning_engineering.training.engine import ModelInputs

_STATE_VERSION = 2
FeatureSample = Tensor | dict[str, Tensor]


def _feature_signature(sample: FeatureSample) -> tuple[object, ...]:
    if isinstance(sample, Tensor):
        return ("tensor", tuple(sample.shape), sample.dtype)
    return (
        "mapping",
        tuple((name, tuple(value.shape), value.dtype) for name, value in sorted(sample.items())),
    )


def _target_signature(sample: Tensor) -> tuple[object, ...]:
    return (tuple(sample.shape), sample.dtype)


def _clone_feature_sample(sample: FeatureSample) -> FeatureSample:
    if isinstance(sample, Tensor):
        return sample.detach().clone()
    return {name: value.detach().clone() for name, value in sample.items()}


class ReservoirReplayBuffer:
    """Fixed-capacity replay memory using Algorithm R reservoir sampling.

    Each retained sample is a detached CPU copy. Inputs may be a feature tensor
    or a mapping of named tensors, such as a padded sequence and its valid
    length. All samples in a buffer must share the same structure, shape, and
    dtype. Targets are stored with their matching input sample.
    """

    def __init__(self, capacity: int, *, seed: int = 42) -> None:
        if capacity < 1:
            raise ValueError("capacity must be greater than zero")
        if seed < 0:
            raise ValueError("seed must be non-negative")
        self.capacity = capacity
        self._random = random.Random(seed)
        self._features: list[FeatureSample] = []
        self._targets: list[Tensor] = []
        self._seen_samples = 0

    def __len__(self) -> int:
        return len(self._features)

    @property
    def seen_samples(self) -> int:
        """Number of stream samples observed, including samples not retained."""

        return self._seen_samples

    def add_batch(self, features: ModelInputs, targets: Tensor) -> None:
        """Update the reservoir with CPU tensor or named-tensor inputs."""

        if not isinstance(targets, Tensor):
            raise TypeError("targets must be a torch.Tensor")
        if targets.ndim < 1:
            raise ValueError("targets must include a batch dimension")
        if targets.device.type != "cpu":
            raise ValueError("replay samples must reside on CPU")

        if isinstance(features, Tensor):
            if features.ndim < 2:
                raise ValueError("features must include a batch dimension and sample dimensions")
            if features.device.type != "cpu":
                raise ValueError("replay samples must reside on CPU")
            batch_size = int(features.shape[0])
            first_feature: FeatureSample = features[0] if batch_size else features
        else:
            if not isinstance(features, Mapping):
                raise TypeError("features must be a tensor or a mapping of named tensors")
            if not features:
                raise ValueError("named features must not be empty")
            for name, value in features.items():
                if not isinstance(name, str) or not name:
                    raise TypeError("feature names must be non-empty strings")
                if not isinstance(value, Tensor):
                    raise TypeError(f"named feature {name!r} must be a torch.Tensor")
                if value.ndim < 1:
                    raise ValueError(f"named feature {name!r} must include a batch dimension")
                if value.device.type != "cpu":
                    raise ValueError("replay samples must reside on CPU")
            batch_sizes = {int(value.shape[0]) for value in features.values()}
            if len(batch_sizes) != 1:
                raise ValueError("all named features must have the same batch size")
            batch_size = next(iter(batch_sizes))
            first_feature = (
                {name: value[0] for name, value in features.items()} if batch_size else {}
            )

        if batch_size < 1:
            raise ValueError("features must contain at least one sample")
        if int(targets.shape[0]) != batch_size:
            raise ValueError("features and targets must contain the same number of samples")

        if self._features:
            if _feature_signature(first_feature) != _feature_signature(self._features[0]):
                raise ValueError(
                    "feature structure, shape, and dtype must remain consistent across batches"
                )
            if _target_signature(targets[0]) != _target_signature(self._targets[0]):
                raise ValueError("target shape and dtype must remain consistent across batches")

        for index in range(batch_size):
            self._seen_samples += 1
            if len(self._features) < self.capacity:
                replacement_index = len(self._features)
            else:
                replacement_index = self._random.randrange(self._seen_samples)
                if replacement_index >= self.capacity:
                    continue

            if isinstance(features, Tensor):
                feature_copy: FeatureSample = features[index].detach().clone()
            else:
                feature_copy = {
                    name: value[index].detach().clone() for name, value in features.items()
                }
            target_copy = targets[index].detach().clone()
            if replacement_index == len(self._features):
                self._features.append(feature_copy)
                self._targets.append(target_copy)
            else:
                self._features[replacement_index] = feature_copy
                self._targets[replacement_index] = target_copy

    def sample(self, batch_size: int) -> tuple[ModelInputs, Tensor]:
        """Sample without replacement, returning at most the available count."""

        if batch_size < 1:
            raise ValueError("batch_size must be greater than zero")
        if not self._features:
            raise ValueError("cannot sample from an empty replay buffer")
        sample_count = min(batch_size, len(self._features))
        selected_indices = self._random.sample(range(len(self._features)), sample_count)
        selected_features = [self._features[index] for index in selected_indices]

        first_sample = selected_features[0]
        if isinstance(first_sample, Tensor):
            sampled_features: ModelInputs = torch.stack(cast(list[Tensor], selected_features))
        else:
            first_mapping = first_sample
            selected_mappings = cast(list[dict[str, Tensor]], selected_features)
            sampled_features = {
                name: torch.stack([sample[name] for sample in selected_mappings])
                for name in first_mapping
            }

        return (
            sampled_features,
            torch.stack([self._targets[index] for index in selected_indices]),
        )

    def state_dict(self) -> dict[str, Any]:
        """Return a detached state snapshot suitable for trusted checkpoint storage."""

        return {
            "state_version": _STATE_VERSION,
            "capacity": self.capacity,
            "seen_samples": self._seen_samples,
            "features": [_clone_feature_sample(sample) for sample in self._features],
            "targets": [target.clone() for target in self._targets],
            "random_state": self._random.getstate(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore version 1 tensor states or version 2 tensor/named-input states."""

        state_version = state.get("state_version")
        if state_version not in (1, _STATE_VERSION):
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

        restored_features: list[FeatureSample] = []
        for sample in features:
            if isinstance(sample, Tensor):
                if sample.device.type != "cpu":
                    raise ValueError("replay-buffer feature state must contain CPU tensors")
                restored_features.append(sample.detach().clone())
            elif state_version == _STATE_VERSION and isinstance(sample, dict) and sample:
                if any(
                    not isinstance(name, str)
                    or not name
                    or not isinstance(value, Tensor)
                    or value.device.type != "cpu"
                    for name, value in sample.items()
                ):
                    raise ValueError("replay-buffer named feature state is invalid")
                restored_features.append(
                    {name: value.detach().clone() for name, value in sample.items()}
                )
            else:
                raise ValueError("replay-buffer feature state must contain CPU tensors or mappings")

        restored_targets: list[Tensor] = []
        for target in targets:
            if not isinstance(target, Tensor) or target.device.type != "cpu":
                raise ValueError("replay-buffer target state must contain CPU tensors")
            restored_targets.append(target.detach().clone())

        for previous, current in zip(restored_features, restored_features[1:], strict=False):
            if _feature_signature(previous) != _feature_signature(current):
                raise ValueError("replay-buffer feature samples have inconsistent structures")
        for previous, current in zip(restored_targets, restored_targets[1:], strict=False):
            if _target_signature(previous) != _target_signature(current):
                raise ValueError("replay-buffer target samples have inconsistent shapes or dtypes")

        random_state = state.get("random_state")
        if not isinstance(random_state, tuple):
            raise ValueError("invalid replay-buffer random state")
        restored_random = random.Random()
        try:
            restored_random.setstate(random_state)
        except (TypeError, ValueError) as error:
            raise ValueError("invalid replay-buffer random state") from error

        self._random = restored_random
        self._features = restored_features
        self._targets = restored_targets
        self._seen_samples = seen_samples

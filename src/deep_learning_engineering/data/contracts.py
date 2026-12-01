"""Dataset contracts for in-memory supervised classification data."""

from __future__ import annotations

import torch
from torch.utils.data import Dataset


class TensorClassificationDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """A validated CPU-resident dataset of floating-point features and integer labels.

    Features have shape (samples, features). Targets have shape (samples,) and
    use torch.int64, as expected by PyTorch classification losses.
    """

    def __init__(self, features: torch.Tensor, targets: torch.Tensor) -> None:
        if features.ndim != 2:
            raise ValueError("features must have shape (samples, features)")
        if targets.ndim != 1:
            raise ValueError("targets must have shape (samples,)")
        if features.shape[0] != targets.shape[0]:
            raise ValueError("features and targets must contain the same number of samples")
        if features.shape[0] < 2:
            raise ValueError("at least two samples are required")
        if features.shape[1] < 1:
            raise ValueError("features must contain at least one feature")
        if not features.is_floating_point():
            raise TypeError("features must use a floating-point dtype")
        if targets.dtype != torch.long:
            raise TypeError("targets must use torch.int64 (torch.long)")
        if features.device.type != "cpu" or targets.device.type != "cpu":
            raise ValueError(
                "dataset tensors must reside on CPU; move batches to the target device"
            )
        if not bool(torch.isfinite(features).all()):
            raise ValueError("features must contain only finite values")
        if bool((targets < 0).any()):
            raise ValueError("classification targets must be non-negative")

        # Own an immutable snapshot: detach().contiguous() alone may alias
        # caller-owned storage when the source tensor is already contiguous.
        self.features = features.detach().clone(memory_format=torch.contiguous_format)
        self.targets = targets.detach().clone(memory_format=torch.contiguous_format)

    def __len__(self) -> int:
        return int(self.features.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.features[index], self.targets[index]

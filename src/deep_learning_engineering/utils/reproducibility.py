"""Random-seed setup for repeatable experiments."""

from __future__ import annotations

import random
from contextlib import suppress

import torch


def seed_everything(seed: int, *, deterministic_algorithms: bool = False) -> None:
    """Seed Python, NumPy when installed, and PyTorch random generators.

    Deterministic algorithms are opt-in because they can reduce performance or
    raise when an operation has no deterministic implementation on the active
    device. Hardware, kernels, data-loader worker behavior, and external data
    transformations can still affect reproducibility.
    """

    if seed < 0:
        raise ValueError("seed must be non-negative")
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    with suppress(ImportError):
        import numpy as np

        np.random.seed(seed)

    torch.use_deterministic_algorithms(deterministic_algorithms)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = not deterministic_algorithms
        torch.backends.cudnn.deterministic = deterministic_algorithms

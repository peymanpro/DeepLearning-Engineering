"""Atomic, versioned checkpoints for recoverable PyTorch training."""

from __future__ import annotations

import os
import random
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.amp import GradScaler
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler, ReduceLROnPlateau

_CHECKPOINT_FORMAT_VERSION = 1


@dataclass(frozen=True, slots=True)
class LoadedCheckpoint:
    """Non-tensor training metadata restored from a checkpoint."""

    epoch: int
    metadata: dict[str, Any]


def _capture_numpy_rng_state() -> dict[str, Any] | None:
    try:
        import numpy as np
    except ImportError:
        return None
    algorithm, keys, position, has_gaussian, cached_gaussian = np.random.get_state()
    return {
        "algorithm": algorithm,
        "keys": keys.tolist(),
        "position": position,
        "has_gaussian": has_gaussian,
        "cached_gaussian": cached_gaussian,
    }


def _restore_numpy_rng_state(state: dict[str, Any] | None) -> None:
    if state is None:
        return
    try:
        import numpy as np
    except ImportError:
        return
    np.random.set_state(
        (
            state["algorithm"],
            np.asarray(state["keys"], dtype=np.uint32),
            state["position"],
            state["has_gaussian"],
            state["cached_gaussian"],
        )
    )


def save_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: Optimizer,
    epoch: int,
    scheduler: LRScheduler | ReduceLROnPlateau | None = None,
    metadata: Mapping[str, Any] | None = None,
    data_loader_generator: torch.Generator | None = None,
    scaler: GradScaler | None = None,
) -> None:
    """Atomically persist model, optimizer, scheduler, and RNG states.

    Checkpoints contain state dictionaries rather than pickled model classes. Only
    load checkpoints from sources you trust; callers should keep metadata to
    primitive values and tensors so restricted weights-only loading remains possible.
    """

    if epoch < 0:
        raise ValueError("epoch must be non-negative")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format_version": _CHECKPOINT_FORMAT_VERSION,
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "metadata": dict(metadata or {}),
        "python_rng_state": random.getstate(),
        "numpy_rng_state": _capture_numpy_rng_state(),
        "torch_rng_state": torch.random.get_rng_state(),
        "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "data_loader_generator_state": (
            data_loader_generator.get_state() if data_loader_generator is not None else None
        ),
    }

    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=destination.parent,
    )
    os.close(file_descriptor)
    try:
        torch.save(payload, temporary_name)
        os.replace(temporary_name, destination)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)


def load_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: LRScheduler | ReduceLROnPlateau | None = None,
    map_location: str | torch.device = "cpu",
    data_loader_generator: torch.Generator | None = None,
    scaler: GradScaler | None = None,
    restore_rng_state: bool = True,
) -> LoadedCheckpoint:
    """Restore a training checkpoint and return its epoch and metadata.

    weights_only=True is explicit to avoid unrestricted pickle deserialization.
    It reduces, but does not eliminate, risks from untrusted or malformed files.
    """

    payload = torch.load(path, map_location=map_location, weights_only=True)
    if not isinstance(payload, dict) or payload.get("format_version") != _CHECKPOINT_FORMAT_VERSION:
        raise ValueError("unsupported or invalid checkpoint format")

    saved_scheduler_state = payload.get("scheduler_state_dict")
    generator_state = payload.get("data_loader_generator_state")
    saved_scaler_state = payload.get("scaler_state_dict")
    if scaler is not None and saved_scaler_state is None:
        raise ValueError("a GradScaler was supplied but the checkpoint has no scaler state")
    if scaler is None and saved_scaler_state is not None:
        raise ValueError("checkpoint contains scaler state but no GradScaler was supplied")
    if scheduler is not None and saved_scheduler_state is None:
        raise ValueError("a scheduler was supplied but the checkpoint has no scheduler state")
    if scheduler is None and saved_scheduler_state is not None:
        raise ValueError("checkpoint contains scheduler state but no scheduler was supplied")
    if data_loader_generator is not None and generator_state is None:
        raise ValueError("a data-loader generator was supplied but no state was saved")

    model.load_state_dict(payload["model_state_dict"])
    optimizer.load_state_dict(payload["optimizer_state_dict"])
    if scheduler is not None:
        if not isinstance(saved_scheduler_state, dict):
            raise ValueError("checkpoint contains an invalid scheduler state")
        scheduler.load_state_dict(saved_scheduler_state)
    if scaler is not None:
        if not isinstance(saved_scaler_state, dict):
            raise ValueError("checkpoint contains an invalid GradScaler state")
        scaler.load_state_dict(saved_scaler_state)
    if data_loader_generator is not None:
        if not isinstance(generator_state, torch.Tensor):
            raise ValueError("checkpoint contains an invalid data-loader generator state")
        data_loader_generator.set_state(generator_state.cpu())

    if restore_rng_state:
        random.setstate(payload["python_rng_state"])
        _restore_numpy_rng_state(payload.get("numpy_rng_state"))
        torch.random.set_rng_state(payload["torch_rng_state"].cpu())
        cuda_states = payload.get("cuda_rng_state_all", [])
        if cuda_states and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([state.cpu() for state in cuda_states])

    return LoadedCheckpoint(epoch=int(payload["epoch"]), metadata=dict(payload.get("metadata", {})))

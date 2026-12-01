"""Structured runtime and reproducibility metadata for experiment records."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from numbers import Integral
from typing import Any

import torch

from deep_learning_engineering import __version__


def _optional_version(distribution: str) -> str | None:
    try:
        return version(distribution)
    except PackageNotFoundError:
        return None


def _validate_json_mapping(value: Mapping[str, Any], *, name: str) -> dict[str, Any]:
    try:
        encoded = json.dumps(dict(value), sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must contain finite JSON-compatible values") from error
    decoded = json.loads(encoded)
    if not isinstance(decoded, dict):
        raise ValueError(f"{name} must be a JSON object")
    return decoded


def _is_non_negative_integer(value: object) -> bool:
    """Return whether a value is an integer seed but not a boolean."""

    return isinstance(value, Integral) and not isinstance(value, bool) and value >= 0


def _validate_indices(name: str, values: Sequence[object]) -> list[int]:
    normalized: list[int] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
            raise ValueError(f"{name} must contain non-negative integers")
        normalized.append(int(value))
    if len(set(normalized)) != len(normalized):
        raise ValueError(f"{name} must not contain duplicate indices")
    return normalized


def capture_experiment_metadata(
    *,
    seed: int,
    device: str | torch.device = "cpu",
    dataset_fingerprint: str | None = None,
    split_strategy: str | None = None,
    train_indices: Sequence[int] | None = None,
    validation_indices: Sequence[int] | None = None,
    test_indices: Sequence[int] | None = None,
    split_seed: int | None = None,
    config: Mapping[str, Any] | None = None,
    code_revision: str | None = None,
) -> dict[str, Any]:
    """Capture a JSON-safe, auditable record of one experiment's environment.

    Split indices are represented by counts and a SHA-256 digest rather than
    copied verbatim into metadata. This avoids bloating tracking stores while
    still making exact row partitions verifiable when their original lists are
    retained with the experiment artifacts.
    """

    if not _is_non_negative_integer(seed):
        raise ValueError("seed must be a non-negative integer")
    if split_seed is not None and not _is_non_negative_integer(split_seed):
        raise ValueError("split_seed must be a non-negative integer")
    if (train_indices is None) != (validation_indices is None):
        raise ValueError("train_indices and validation_indices must be supplied together")

    train_values: list[int] | None = None
    validation_values: list[int] | None = None
    test_values: list[int] | None = None
    split_fingerprint: str | None = None
    if test_indices is not None and train_indices is None:
        raise ValueError("train_indices and validation_indices are required with test_indices")
    if train_indices is not None and validation_indices is not None:
        train_values = _validate_indices("train_indices", train_indices)
        validation_values = _validate_indices("validation_indices", validation_indices)
        if not train_values or not validation_values:
            raise ValueError("train and validation partitions must not be empty")
        if set(train_values).intersection(validation_values):
            raise ValueError("train and validation indices must be disjoint")
        split_payload_values: dict[str, list[int]] = {
            "train": train_values,
            "validation": validation_values,
        }
        if test_indices is not None:
            test_values = _validate_indices("test_indices", test_indices)
            if not test_values:
                raise ValueError("test partition must not be empty")
            if set(train_values).intersection(test_values):
                raise ValueError("train and test indices must be disjoint")
            if set(validation_values).intersection(test_values):
                raise ValueError("validation and test indices must be disjoint")
            split_payload_values["test"] = test_values
        split_payload = json.dumps(
            split_payload_values,
            separators=(",", ":"),
        ).encode("utf-8")
        split_fingerprint = hashlib.sha256(split_payload).hexdigest()

    target_device = torch.device(device)
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if target_device.type == "mps":
        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend is None or not mps_backend.is_available():
            raise RuntimeError("MPS was requested but is not available")

    device_name: str | None = None
    if target_device.type == "cuda":
        index = target_device.index or 0
        device_name = torch.cuda.get_device_name(index)
    elif target_device.type == "mps":
        device_name = "Apple Metal Performance Shaders"

    split_metadata: dict[str, Any] | None = None
    if train_values is not None and validation_values is not None:
        split_metadata = {
            "strategy": split_strategy,
            "split_seed": split_seed,
            "train_samples": len(train_values),
            "validation_samples": len(validation_values),
            "test_samples": len(test_values) if test_values is not None else None,
            "indices_sha256": split_fingerprint,
        }

    return {
        "schema_version": 1,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "project": {
            "name": "deep-learning-engineering",
            "version": __version__,
            "code_revision": code_revision,
        },
        "reproducibility": {
            "seed": seed,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cudnn_deterministic": (
                torch.backends.cudnn.deterministic if hasattr(torch.backends, "cudnn") else None
            ),
            "cudnn_benchmark": (
                torch.backends.cudnn.benchmark if hasattr(torch.backends, "cudnn") else None
            ),
        },
        "dataset": {
            "fingerprint": dataset_fingerprint,
            "split": split_metadata,
        },
        "runtime": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "device": str(target_device),
            "device_name": device_name,
            "available_optional_libraries": {
                name: _optional_version(name)
                for name in (
                    "numpy",
                    "pandas",
                    "scikit-learn",
                    "torchmetrics",
                    "torchvision",
                    "mlflow",
                )
            },
        },
        "configuration": _validate_json_mapping(config or {}, name="config"),
    }

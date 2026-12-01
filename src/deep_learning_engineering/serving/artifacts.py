"""Versioned, restricted model artifacts for inference and handoff."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

_ARTIFACT_FORMAT_VERSION = 1


@dataclass(frozen=True, slots=True)
class LoadedModelArtifact:
    """JSON model metadata returned after the state dictionary is restored."""

    architecture: str
    model_config: dict[str, Any]
    metadata: dict[str, Any]
    format_version: int


def _json_object(value: Mapping[str, Any], *, name: str) -> str:
    try:
        serialized = json.dumps(
            dict(value),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must contain only finite JSON-compatible values") from error
    return serialized


def save_model_artifact(
    path: str | Path,
    *,
    model: nn.Module,
    architecture: str,
    model_config: Mapping[str, Any],
    metadata: Mapping[str, Any] | None = None,
) -> None:
    """Atomically save weights plus JSON-only construction and provenance metadata.

    The artifact is not a training checkpoint: optimizer/scheduler and RNG
    states are intentionally excluded. State dictionaries and primitive
    metadata allow loading with torch.load(weights_only=True).
    """

    if not architecture.strip():
        raise ValueError("architecture must not be empty")
    model_config_json = _json_object(model_config, name="model_config")
    metadata_json = _json_object(metadata or {}, name="metadata")

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": _ARTIFACT_FORMAT_VERSION,
        "architecture": architecture,
        "model_config_json": model_config_json,
        "metadata_json": metadata_json,
        "model_state_dict": model.state_dict(),
    }

    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=destination.parent,
    )
    os.close(file_descriptor)
    try:
        with open(temporary_name, "wb") as artifact_file:
            torch.save(payload, artifact_file)
            artifact_file.flush()
            os.fsync(artifact_file.fileno())
        os.replace(temporary_name, destination)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)


def load_model_artifact(
    path: str | Path,
    *,
    model: nn.Module,
    expected_architecture: str | None = None,
    map_location: str | torch.device = "cpu",
    strict: bool = True,
) -> LoadedModelArtifact:
    """Load a trusted artifact into a caller-constructed model instance.

    Models are not dynamically instantiated from artifact metadata. The
    application controls the architecture registry and constructs the model
    explicitly before loading its state dictionary.
    """

    payload = torch.load(path, map_location=map_location, weights_only=True)
    if not isinstance(payload, dict) or payload.get("format_version") != _ARTIFACT_FORMAT_VERSION:
        raise ValueError("unsupported or invalid model artifact format")

    architecture = payload.get("architecture")
    if not isinstance(architecture, str) or not architecture.strip():
        raise ValueError("artifact architecture is missing or invalid")
    if expected_architecture is not None and architecture != expected_architecture:
        raise ValueError(
            f"artifact architecture mismatch: expected {expected_architecture!r}, "
            f"got {architecture!r}"
        )

    try:
        model_config = json.loads(payload["model_config_json"])
        metadata = json.loads(payload["metadata_json"])
    except (KeyError, TypeError, json.JSONDecodeError) as error:
        raise ValueError("artifact metadata is missing or invalid") from error
    if not isinstance(model_config, dict) or not isinstance(metadata, dict):
        raise ValueError("artifact model_config and metadata must be JSON objects")

    state_dict = payload.get("model_state_dict")
    if not isinstance(state_dict, dict):
        raise ValueError("artifact model_state_dict is missing or invalid")
    model.load_state_dict(state_dict, strict=strict)
    return LoadedModelArtifact(
        architecture=architecture,
        model_config=model_config,
        metadata=metadata,
        format_version=_ARTIFACT_FORMAT_VERSION,
    )

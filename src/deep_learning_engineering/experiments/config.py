"""Versioned JSON configuration for reproducible classification experiments."""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar, Literal

OptimizerName = Literal["adam", "adamw", "sgd"]
SplitStrategy = Literal["random", "stratified", "group", "chronological"]
Precision = Literal["fp32", "fp16", "bf16"]


def _json_object(value: Mapping[str, Any], *, name: str) -> dict[str, Any]:
    try:
        encoded = json.dumps(
            dict(value),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        decoded = json.loads(encoded)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite JSON-compatible object") from error
    if not isinstance(decoded, dict):
        raise ValueError(f"{name} must be a JSON object")
    return decoded


def _freeze_json(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze_json(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze_json(item) for item in value)
    return value


def _thaw_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw_json(item) for item in value]
    return value


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    """Immutable, schema-versioned configuration for a tabular classification run.

    The experiment seed controls model initialization, training randomness, and
    the train-loader generator. The split seed is recorded separately because
    dataset partitioning is prepared before the experiment runner is invoked.
    """

    SCHEMA_VERSION: ClassVar[int] = 1

    name: str
    architecture: str
    model_config: Mapping[str, Any]
    epochs: int = 20
    batch_size: int = 64
    learning_rate: float = 1e-3
    optimizer: OptimizerName = "adamw"
    weight_decay: float = 0.0
    momentum: float = 0.9
    seed: int = 42
    split_seed: int = 42
    split_strategy: SplitStrategy = "stratified"
    validation_fraction: float = 0.15
    test_fraction: float = 0.15
    device: str = "cpu"
    precision: Precision = "fp32"
    grad_clip_norm: float | None = None
    accumulate_grad_batches: int = 1
    deterministic_algorithms: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a non-empty string")
        if not isinstance(self.architecture, str) or not self.architecture.strip():
            raise ValueError("architecture must be a non-empty string")
        if not isinstance(self.device, str) or not self.device.strip():
            raise ValueError("device must be a non-empty string")
        if self.optimizer not in ("adam", "adamw", "sgd"):
            raise ValueError("optimizer must be one of: adam, adamw, sgd")
        if self.split_strategy not in ("random", "stratified", "group", "chronological"):
            raise ValueError(
                "split_strategy must be one of: random, stratified, group, chronological"
            )
        if self.precision not in ("fp32", "fp16", "bf16"):
            raise ValueError("precision must be one of: fp32, fp16, bf16")

        for field_name in ("epochs", "batch_size", "accumulate_grad_batches"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{field_name} must be a positive integer")
        for field_name in ("seed", "split_seed"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{field_name} must be a non-negative integer")

        numeric_values = {
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "momentum": self.momentum,
            "validation_fraction": self.validation_fraction,
            "test_fraction": self.test_fraction,
        }
        for field_name, value in numeric_values.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{field_name} must be a finite number")
            if not math.isfinite(value):
                raise ValueError(f"{field_name} must be finite")

        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be greater than zero")
        if self.weight_decay < 0.0:
            raise ValueError("weight_decay must be non-negative")
        if not 0.0 <= self.momentum < 1.0:
            raise ValueError("momentum must be in the range [0, 1)")
        if not 0.0 < self.validation_fraction < 1.0:
            raise ValueError("validation_fraction must be between zero and one")
        if not 0.0 < self.test_fraction < 1.0:
            raise ValueError("test_fraction must be between zero and one")
        if self.validation_fraction + self.test_fraction >= 1.0:
            raise ValueError("validation_fraction + test_fraction must be less than one")
        if self.grad_clip_norm is not None and (
            isinstance(self.grad_clip_norm, bool)
            or not isinstance(self.grad_clip_norm, (int, float))
            or not math.isfinite(self.grad_clip_norm)
            or self.grad_clip_norm <= 0.0
        ):
            raise ValueError("grad_clip_norm must be finite and greater than zero")
        if not isinstance(self.deterministic_algorithms, bool):
            raise ValueError("deterministic_algorithms must be a boolean")

        normalized_model_config = _json_object(self.model_config, name="model_config")
        object.__setattr__(self, "model_config", _freeze_json(normalized_model_config))

    @property
    def schema_version(self) -> int:
        """Return the configuration schema version used by serialization."""

        return self.SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        """Return a detached, JSON-compatible configuration dictionary."""

        values = {field.name: getattr(self, field.name) for field in fields(self) if field.init}
        values["model_config"] = _thaw_json(self.model_config)
        values["schema_version"] = self.SCHEMA_VERSION
        return _json_object(values, name="experiment configuration")

    def to_json(self) -> str:
        """Serialize the configuration using canonical JSON formatting."""

        return json.dumps(self.to_dict(), sort_keys=True, indent=2, allow_nan=False)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ExperimentConfig:
        """Parse a configuration dictionary and reject unknown schema versions or keys."""

        if not isinstance(value, Mapping):
            raise ValueError("experiment configuration must be a JSON object")
        if any(not isinstance(key, str) for key in value):
            raise ValueError("experiment configuration keys must be strings")
        schema_version = value.get("schema_version")
        if (
            isinstance(schema_version, bool)
            or not isinstance(schema_version, int)
            or schema_version != cls.SCHEMA_VERSION
        ):
            raise ValueError(
                f"unsupported experiment configuration schema_version: {schema_version!r}"
            )

        allowed_keys = {field.name for field in fields(cls) if field.init}
        supplied_keys = set(value).difference({"schema_version"})
        unknown_keys = supplied_keys.difference(allowed_keys)
        if unknown_keys:
            raise ValueError(f"unknown experiment configuration fields: {sorted(unknown_keys)}")

        arguments = {key: value[key] for key in supplied_keys}
        try:
            return cls(**arguments)
        except TypeError as error:
            raise ValueError(f"invalid experiment configuration: {error}") from error

    @classmethod
    def from_json(cls, value: str) -> ExperimentConfig:
        """Parse JSON text into a validated configuration."""

        try:
            decoded = json.loads(value)
        except json.JSONDecodeError as error:
            raise ValueError("experiment configuration is not valid JSON") from error
        if not isinstance(decoded, dict):
            raise ValueError("experiment configuration must be a JSON object")
        return cls.from_dict(decoded)

    def save_json(self, path: str | Path) -> None:
        """Atomically persist this configuration as UTF-8 JSON."""

        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=destination.parent,
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as output:
                output.write(self.to_json())
                output.write("\n")
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary_name, destination)
        finally:
            if os.path.exists(temporary_name):
                os.unlink(temporary_name)

    @classmethod
    def load_json(cls, path: str | Path) -> ExperimentConfig:
        """Load and validate a JSON configuration file."""

        return cls.from_json(Path(path).read_text(encoding="utf-8"))

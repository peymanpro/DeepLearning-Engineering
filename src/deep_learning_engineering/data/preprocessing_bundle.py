"""Safe, versioned JSON state for portable tabular inference preprocessing."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import torch

JSONScalar = str | int | float | bool


def _json_scalar(value: Any, *, name: str) -> JSONScalar:
    """Normalize supported NumPy/Python scalar values into safe JSON primitives."""

    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
        return float(value)
    if isinstance(value, str):
        return value
    raise ValueError(f"{name} must contain only string, boolean, integer, or finite float values")


def _scalar_key(value: JSONScalar) -> tuple[str, str]:
    """Build a type-sensitive key so JSON booleans and integers never collide."""

    return type(value).__name__, json.dumps(value, allow_nan=False, separators=(",", ":"))


def _finite_number(value: object, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite JSON number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _json_object(value: Mapping[str, Any], *, name: str) -> dict[str, Any]:
    try:
        serialized = json.dumps(
            dict(value),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        decoded = json.loads(serialized)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must contain only finite JSON-compatible values") from error
    if not isinstance(decoded, dict):
        raise ValueError(f"{name} must be a JSON object")
    return decoded


@dataclass(frozen=True, slots=True)
class NumericFeatureState:
    """Fitted median-imputation and standardization state for one numeric column."""

    column: str
    impute_value: float
    mean: float
    scale: float

    def __post_init__(self) -> None:
        if not isinstance(self.column, str) or not self.column:
            raise ValueError("numeric feature column must be a non-empty string")
        for field_name in ("impute_value", "mean", "scale"):
            value = getattr(self, field_name)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"numeric feature {field_name} must be finite")
        if self.scale <= 0.0:
            raise ValueError("numeric feature scale must be greater than zero")

    def to_dict(self) -> dict[str, Any]:
        return {
            "column": self.column,
            "impute_value": float(self.impute_value),
            "mean": float(self.mean),
            "scale": float(self.scale),
        }


@dataclass(frozen=True, slots=True)
class CategoricalFeatureState:
    """Fitted most-frequent imputation and one-hot vocabulary for one column."""

    column: str
    impute_value: str
    categories: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.column, str) or not self.column:
            raise ValueError("categorical feature column must be a non-empty string")
        if not isinstance(self.impute_value, str):
            raise ValueError("categorical impute_value must be a string")
        categories = tuple(self.categories)
        if not categories:
            raise ValueError("categorical feature must contain at least one category")
        if any(not isinstance(category, str) for category in categories):
            raise ValueError("categorical vocabulary values must be strings")
        if len(set(categories)) != len(categories):
            raise ValueError("categorical vocabulary values must be unique")
        if self.impute_value not in categories:
            raise ValueError("categorical impute_value must exist in its fitted vocabulary")
        object.__setattr__(self, "categories", categories)

    def to_dict(self) -> dict[str, Any]:
        return {
            "column": self.column,
            "impute_value": self.impute_value,
            "categories": list(self.categories),
        }


@dataclass(frozen=True, slots=True)
class TabularPreprocessingBundle:
    """Portable, non-executable preprocessing state for tabular classification.

    The bundle contains only JSON primitives. It does not deserialize Python
    estimator instances, pickle objects, or import arbitrary code. It reproduces
    the project's supported train-fitted pipeline: numeric median imputation,
    StandardScaler transformation, categorical most-frequent imputation, and
    dense OneHotEncoder(handle_unknown="ignore") transformation.
    """

    SCHEMA_VERSION: ClassVar[int] = 1

    feature_columns: tuple[str, ...]
    numeric_features: tuple[NumericFeatureState, ...]
    categorical_features: tuple[CategoricalFeatureState, ...]
    transformed_feature_names: tuple[str, ...]
    target_column: str
    class_labels: tuple[JSONScalar, ...]
    source_sha256: str | None = None

    def __post_init__(self) -> None:
        feature_columns = tuple(self.feature_columns)
        numeric_features = tuple(self.numeric_features)
        categorical_features = tuple(self.categorical_features)
        transformed_names = tuple(self.transformed_feature_names)
        if not feature_columns or any(
            not isinstance(column, str) or not column for column in feature_columns
        ):
            raise ValueError("feature_columns must contain non-empty string column names")
        if len(set(feature_columns)) != len(feature_columns):
            raise ValueError("feature_columns must be unique")
        if not isinstance(self.target_column, str) or not self.target_column:
            raise ValueError("target_column must not be empty")
        if any(not isinstance(item, NumericFeatureState) for item in numeric_features):
            raise ValueError("numeric_features must contain NumericFeatureState values")
        if any(not isinstance(item, CategoricalFeatureState) for item in categorical_features):
            raise ValueError("categorical_features must contain CategoricalFeatureState values")
        if any(not isinstance(name, str) or not name for name in transformed_names):
            raise ValueError("transformed_feature_names must contain non-empty strings")
        object.__setattr__(self, "feature_columns", feature_columns)
        object.__setattr__(self, "numeric_features", numeric_features)
        object.__setattr__(self, "categorical_features", categorical_features)
        object.__setattr__(self, "transformed_feature_names", transformed_names)

        numeric_columns = tuple(item.column for item in numeric_features)
        categorical_columns = tuple(item.column for item in categorical_features)
        if len(set(numeric_columns)) != len(numeric_columns):
            raise ValueError("numeric feature columns must be unique")
        if len(set(categorical_columns)) != len(categorical_columns):
            raise ValueError("categorical feature columns must be unique")
        if set(numeric_columns).intersection(categorical_columns):
            raise ValueError("numeric and categorical feature columns must be disjoint")
        if set(numeric_columns).union(categorical_columns) != set(self.feature_columns):
            raise ValueError("numeric and categorical columns must cover the feature schema")

        expected_output_count = len(self.numeric_features) + sum(
            len(item.categories) for item in self.categorical_features
        )
        if expected_output_count < 1:
            raise ValueError("bundle must produce at least one transformed feature")
        if len(transformed_names) != expected_output_count:
            raise ValueError("transformed_feature_names count does not match preprocessing state")
        if len(set(transformed_names)) != len(transformed_names):
            raise ValueError("transformed_feature_names must be unique")

        if len(self.class_labels) < 2:
            raise ValueError("class_labels must contain at least two classes")
        normalized_labels = tuple(
            _json_scalar(value, name="class_labels") for value in self.class_labels
        )
        keys = tuple(_scalar_key(value) for value in normalized_labels)
        if len(set(keys)) != len(keys):
            raise ValueError("class_labels must be unique")
        object.__setattr__(self, "class_labels", normalized_labels)

        if self.source_sha256 is not None:
            if not isinstance(self.source_sha256, str):
                raise ValueError("source_sha256 must be a lowercase SHA-256 hexadecimal digest")
            if len(self.source_sha256) != 64 or any(
                character not in "0123456789abcdef" for character in self.source_sha256
            ):
                raise ValueError("source_sha256 must be a lowercase SHA-256 hexadecimal digest")

    @property
    def schema_version(self) -> int:
        """Return the version of the JSON preprocessing-bundle schema."""

        return self.SCHEMA_VERSION

    @property
    def feature_count(self) -> int:
        """Number of dense model input features produced by this bundle."""

        return len(self.transformed_feature_names)

    @property
    def class_count(self) -> int:
        """Number of target classes encoded by the bundle."""

        return len(self.class_labels)

    @property
    def fingerprint(self) -> str:
        """SHA-256 digest of the canonical JSON bundle configuration."""

        encoded = json.dumps(
            self.to_dict(),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        """Return the complete bundle as finite JSON-compatible primitives."""

        payload = {
            "schema_version": self.SCHEMA_VERSION,
            "feature_columns": list(self.feature_columns),
            "numeric_features": [feature.to_dict() for feature in self.numeric_features],
            "categorical_features": [feature.to_dict() for feature in self.categorical_features],
            "transformed_feature_names": list(self.transformed_feature_names),
            "target_column": self.target_column,
            "class_labels": list(self.class_labels),
            "source_sha256": self.source_sha256,
        }
        return _json_object(payload, name="tabular preprocessing bundle")

    def to_json(self) -> str:
        """Serialize the bundle using deterministic, human-readable JSON."""

        return json.dumps(self.to_dict(), sort_keys=True, indent=2, allow_nan=False)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> TabularPreprocessingBundle:
        """Parse and strictly validate a JSON-compatible bundle dictionary."""

        if not isinstance(value, Mapping):
            raise ValueError("preprocessing bundle must be a JSON object")
        expected_keys = {
            "schema_version",
            "feature_columns",
            "numeric_features",
            "categorical_features",
            "transformed_feature_names",
            "target_column",
            "class_labels",
            "source_sha256",
        }
        supplied_keys = set(value)
        if supplied_keys != expected_keys:
            missing = expected_keys.difference(supplied_keys)
            unknown = supplied_keys.difference(expected_keys)
            raise ValueError(
                f"preprocessing bundle keys mismatch; missing={sorted(missing)}, "
                f"unknown={sorted(unknown)}"
            )
        version = value["schema_version"]
        if type(version) is not int or version != cls.SCHEMA_VERSION:
            raise ValueError(f"unsupported preprocessing bundle schema_version: {version!r}")

        feature_columns = value["feature_columns"]
        numeric_values = value["numeric_features"]
        categorical_values = value["categorical_features"]
        transformed_names = value["transformed_feature_names"]
        class_labels = value["class_labels"]
        target_column = value["target_column"]
        source_sha256 = value["source_sha256"]

        if not isinstance(feature_columns, list) or not all(
            isinstance(column, str) for column in feature_columns
        ):
            raise ValueError("feature_columns must be a list of strings")
        if not isinstance(numeric_values, list) or not isinstance(categorical_values, list):
            raise ValueError("numeric_features and categorical_features must be lists")
        if not isinstance(transformed_names, list) or not all(
            isinstance(name, str) for name in transformed_names
        ):
            raise ValueError("transformed_feature_names must be a list of strings")
        if not isinstance(class_labels, list):
            raise ValueError("class_labels must be a list")
        if not isinstance(target_column, str):
            raise ValueError("target_column must be a string")
        if source_sha256 is not None and not isinstance(source_sha256, str):
            raise ValueError("source_sha256 must be a string or null")

        numeric_features: list[NumericFeatureState] = []
        for index, raw in enumerate(numeric_values):
            if not isinstance(raw, Mapping) or set(raw) != {
                "column",
                "impute_value",
                "mean",
                "scale",
            }:
                raise ValueError(f"numeric_features[{index}] has an invalid shape")
            column = raw["column"]
            if not isinstance(column, str):
                raise ValueError(f"numeric_features[{index}].column must be a string")
            numeric_features.append(
                NumericFeatureState(
                    column=column,
                    impute_value=_finite_number(
                        raw["impute_value"],
                        name=f"numeric_features[{index}].impute_value",
                    ),
                    mean=_finite_number(raw["mean"], name=f"numeric_features[{index}].mean"),
                    scale=_finite_number(raw["scale"], name=f"numeric_features[{index}].scale"),
                )
            )

        categorical_features: list[CategoricalFeatureState] = []
        for index, raw in enumerate(categorical_values):
            if not isinstance(raw, Mapping) or set(raw) != {
                "column",
                "impute_value",
                "categories",
            }:
                raise ValueError(f"categorical_features[{index}] has an invalid shape")
            column = raw["column"]
            impute_value = raw["impute_value"]
            categories = raw["categories"]
            if not isinstance(column, str) or not isinstance(impute_value, str):
                raise ValueError(f"categorical_features[{index}] string fields are invalid")
            if not isinstance(categories, list) or not all(
                isinstance(category, str) for category in categories
            ):
                raise ValueError(f"categorical_features[{index}].categories must be strings")
            categorical_features.append(
                CategoricalFeatureState(
                    column=column,
                    impute_value=impute_value,
                    categories=tuple(categories),
                )
            )

        normalized_labels = tuple(
            _json_scalar(label, name=f"class_labels[{index}]")
            for index, label in enumerate(class_labels)
        )
        return cls(
            feature_columns=tuple(feature_columns),
            numeric_features=tuple(numeric_features),
            categorical_features=tuple(categorical_features),
            transformed_feature_names=tuple(transformed_names),
            target_column=target_column,
            class_labels=normalized_labels,
            source_sha256=source_sha256,
        )

    @classmethod
    def from_json(cls, value: str) -> TabularPreprocessingBundle:
        """Parse JSON text and validate all bundle fields."""

        try:
            decoded = json.loads(value)
        except json.JSONDecodeError as error:
            raise ValueError("preprocessing bundle is not valid JSON") from error
        if not isinstance(decoded, dict):
            raise ValueError("preprocessing bundle must be a JSON object")
        return cls.from_dict(decoded)

    def save_json(self, path: str | Path) -> None:
        """Atomically persist the portable preprocessing state as UTF-8 JSON."""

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
    def load_json(cls, path: str | Path) -> TabularPreprocessingBundle:
        """Load and validate a JSON preprocessing bundle."""

        return cls.from_json(Path(path).read_text(encoding="utf-8"))

    def transform_features(self, frame: pd.DataFrame) -> torch.Tensor:
        """Apply the fitted numeric and categorical transformations to new rows."""

        if not isinstance(frame, pd.DataFrame):
            raise TypeError("frame must be a pandas DataFrame")
        if not frame.columns.is_unique:
            raise ValueError("inference dataframe columns must be unique")
        missing = set(self.feature_columns).difference(frame.columns)
        if missing:
            raise ValueError(f"inference data is missing feature columns: {sorted(missing)}")

        row_count = len(frame)
        blocks: list[np.ndarray] = []
        for numeric_feature in self.numeric_features:
            try:
                values = frame[numeric_feature.column].to_numpy(
                    dtype=np.float64,
                    na_value=np.nan,
                )
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"numeric feature {numeric_feature.column!r} contains non-numeric values"
                ) from error
            if np.isinf(values).any():
                raise ValueError(
                    f"numeric feature {numeric_feature.column!r} contains positive or negative infinity"
                )
            imputed = np.where(np.isnan(values), numeric_feature.impute_value, values)
            scaled = (imputed - numeric_feature.mean) / numeric_feature.scale
            blocks.append(scaled.reshape(row_count, 1))

        for categorical_feature in self.categorical_features:
            normalized = (
                frame[categorical_feature.column].astype("string").astype(object).to_numpy()
            )
            category_indices = {
                category: index for index, category in enumerate(categorical_feature.categories)
            }
            encoded = np.zeros(
                (row_count, len(categorical_feature.categories)),
                dtype=np.float32,
            )
            for row_index, raw_value in enumerate(normalized):
                category = (
                    categorical_feature.impute_value
                    if pd.isna(raw_value)
                    else str(raw_value)
                )
                category_index = category_indices.get(category)
                if category_index is not None:
                    encoded[row_index, category_index] = 1.0
            blocks.append(encoded)

        if not blocks:
            raise RuntimeError("preprocessing bundle has no feature transformations")
        transformed = np.concatenate(blocks, axis=1).astype(np.float32, copy=False)
        if transformed.shape != (row_count, self.feature_count):
            raise RuntimeError("preprocessing bundle produced an unexpected feature shape")
        if not np.isfinite(transformed).all():
            raise ValueError("preprocessing bundle produced non-finite features")
        return torch.from_numpy(np.ascontiguousarray(transformed))

    def encode_targets(self, labels: Sequence[Any] | pd.Series) -> torch.Tensor:
        """Encode labels using the class mapping captured from the training split."""

        values = np.asarray(labels, dtype=object)
        if values.ndim != 1:
            raise ValueError("labels must be one-dimensional")
        class_indices = {_scalar_key(label): index for index, label in enumerate(self.class_labels)}
        encoded: list[int] = []
        for value in values:
            if pd.isna(value):
                raise ValueError("labels must not contain missing values")
            normalized = _json_scalar(value, name="labels")
            try:
                encoded.append(class_indices[_scalar_key(normalized)])
            except KeyError as error:
                raise ValueError(
                    "labels contain a class that was not present in the training partition"
                ) from error
        return torch.tensor(encoded, dtype=torch.int64)

    def decode_predictions(
        self,
        class_indices: Sequence[int] | np.ndarray,
    ) -> tuple[JSONScalar, ...]:
        """Map predicted integer class identifiers back to their original labels."""

        indices = np.asarray(class_indices)
        if indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer):
            raise ValueError("class_indices must be a one-dimensional integer sequence")
        if np.issubdtype(indices.dtype, np.bool_):
            raise ValueError("class_indices must not contain booleans")
        decoded: list[JSONScalar] = []
        for index in indices.tolist():
            normalized_index = int(index)
            if not 0 <= normalized_index < self.class_count:
                raise ValueError(f"class index {normalized_index} is out of range")
            decoded.append(self.class_labels[normalized_index])
        return tuple(decoded)

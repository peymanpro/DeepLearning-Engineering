"""Leakage-aware preprocessing for tabular classification data."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from torch.utils.data import DataLoader

from deep_learning_engineering.data.contracts import TensorClassificationDataset
from deep_learning_engineering.data.loading import DataLoaders
from deep_learning_engineering.data.preprocessing_bundle import (
    CategoricalFeatureState,
    NumericFeatureState,
    TabularPreprocessingBundle,
)
from deep_learning_engineering.data.splitting import (
    DatasetPartitions,
    DatasetSplit,
    SplitStrategy,
    split_indices,
    split_train_validation_test_indices,
)


def _normalize_categorical_columns(
    frame: pd.DataFrame,
    columns: Sequence[str],
) -> pd.DataFrame:
    normalized = frame.copy()
    for column in columns:
        normalized[column] = normalized[column].astype("string").astype(object)
    return normalized.where(pd.notna(normalized), np.nan)


@dataclass(slots=True)
class PreparedTabularClassification:
    """Train/validation/test tensors and fitted train-only preprocessing state.

    Use to_preprocessing_bundle() to export the fitted transform as a versioned,
    JSON-only inference contract. New inference data must use transform_features
    or that exported bundle; fitting a new preprocessor on inference data leaks
    information from the inference distribution.
    """

    train_dataset: TensorClassificationDataset
    validation_dataset: TensorClassificationDataset
    split: DatasetSplit | DatasetPartitions
    preprocessor: ColumnTransformer
    label_encoder: LabelEncoder
    feature_columns: tuple[str, ...]
    numeric_columns: tuple[str, ...]
    categorical_columns: tuple[str, ...]
    transformed_feature_names: tuple[str, ...]
    target_column: str
    source_sha256: str | None = None
    test_dataset: TensorClassificationDataset | None = None
    split_seed: int = 42
    validation_fraction: float = 0.2
    test_fraction: float | None = None

    @property
    def class_names(self) -> tuple[Any, ...]:
        """Original target labels in their encoded integer order."""

        return tuple(self.label_encoder.classes_.tolist())

    def to_preprocessing_bundle(self) -> TabularPreprocessingBundle:
        """Export fitted sklearn state as a safe, versioned JSON preprocessing bundle.

        Only the supported numeric and categorical pipelines created by this
        module can be exported. The bundle stores scalar statistics and category
        vocabularies, not executable sklearn objects or pickle payloads.
        """

        numeric_states: list[NumericFeatureState] = []
        if self.numeric_columns:
            numeric_pipeline = self.preprocessor.named_transformers_["numeric"]
            numeric_imputer = numeric_pipeline.named_steps["imputer"]
            numeric_scaler = numeric_pipeline.named_steps["scaler"]
            for index, column in enumerate(self.numeric_columns):
                numeric_states.append(
                    NumericFeatureState(
                        column=column,
                        impute_value=float(numeric_imputer.statistics_[index]),
                        mean=float(numeric_scaler.mean_[index]),
                        scale=float(numeric_scaler.scale_[index]),
                    )
                )

        categorical_states: list[CategoricalFeatureState] = []
        if self.categorical_columns:
            categorical_pipeline = self.preprocessor.named_transformers_["categorical"]
            categorical_imputer = categorical_pipeline.named_steps["imputer"]
            categorical_encoder = categorical_pipeline.named_steps["onehot"]
            for index, column in enumerate(self.categorical_columns):
                impute_value = categorical_imputer.statistics_[index]
                categories = tuple(str(value) for value in categorical_encoder.categories_[index])
                categorical_states.append(
                    CategoricalFeatureState(
                        column=column,
                        impute_value=str(impute_value),
                        categories=categories,
                    )
                )

        class_labels: list[str | int | float | bool] = []
        for value in self.class_names:
            normalized = value.item() if isinstance(value, np.generic) else value
            if type(normalized) not in (str, int, float, bool):
                raise ValueError(
                    "portable preprocessing bundles support string, boolean, integer, "
                    "and finite floating-point target labels"
                )
            if isinstance(normalized, float) and not np.isfinite(normalized):
                raise ValueError("portable preprocessing target labels must be finite")
            class_labels.append(normalized)

        return TabularPreprocessingBundle(
            feature_columns=self.feature_columns,
            numeric_features=tuple(numeric_states),
            categorical_features=tuple(categorical_states),
            transformed_feature_names=self.transformed_feature_names,
            target_column=self.target_column,
            class_labels=tuple(class_labels),
            source_sha256=self.source_sha256,
        )

    def transform_features(self, frame: pd.DataFrame) -> torch.Tensor:
        """Transform new rows with the scaler/imputer/encoder fitted on train rows."""

        missing = set(self.feature_columns).difference(frame.columns)
        if missing:
            raise ValueError(f"inference data is missing feature columns: {sorted(missing)}")
        selected = frame.loc[:, self.feature_columns]
        normalized = _normalize_categorical_columns(selected, self.categorical_columns)
        if self.numeric_columns:
            numeric = normalized.loc[:, self.numeric_columns].to_numpy(
                dtype=np.float64,
                na_value=np.nan,
            )
            if np.isinf(numeric).any():
                raise ValueError("numeric features must not contain positive or negative infinity")
        transformed = self.preprocessor.transform(normalized)
        dense = np.asarray(transformed, dtype=np.float32)
        if dense.ndim != 2 or not np.isfinite(dense).all():
            raise ValueError("transformed features must be a finite two-dimensional matrix")
        return torch.from_numpy(np.ascontiguousarray(dense))

    def encode_targets(self, labels: Sequence[Any] | pd.Series) -> torch.Tensor:
        """Encode labels using the class mapping learned from the training partition."""

        values = np.asarray(labels)
        if values.ndim != 1:
            raise ValueError("labels must be one-dimensional")
        if pd.isna(values).any():
            raise ValueError("labels must not contain missing values")
        try:
            encoded = self.label_encoder.transform(values)
        except ValueError as error:
            raise ValueError(
                "labels contain a class that was not present in the training partition"
            ) from error
        return torch.from_numpy(encoded.astype(np.int64, copy=False))

    def create_loaders(
        self,
        *,
        batch_size: int,
        seed: int = 42,
        num_workers: int = 0,
    ) -> DataLoaders:
        """Build train-shuffled, validation-ordered, and optional test DataLoaders."""

        if batch_size < 1:
            raise ValueError("batch_size must be greater than zero")
        if seed < 0:
            raise ValueError("seed must be non-negative")
        if num_workers < 0:
            raise ValueError("num_workers must be non-negative")

        generator = torch.Generator().manual_seed(seed)
        validation_generator = torch.Generator().manual_seed(seed + 1)
        train_loader = DataLoader(
            self.train_dataset,
            batch_size=batch_size,
            shuffle=True,
            generator=generator,
            num_workers=num_workers,
            drop_last=False,
        )
        validation_loader = DataLoader(
            self.validation_dataset,
            batch_size=batch_size,
            shuffle=False,
            generator=validation_generator,
            num_workers=num_workers,
            drop_last=False,
        )
        test_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]] | None = None
        test_indices: tuple[int, ...] = ()
        if self.test_dataset is not None:
            if not isinstance(self.split, DatasetPartitions):
                raise RuntimeError("test data requires a three-way dataset partition")
            test_loader = DataLoader(
                self.test_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                drop_last=False,
            )
            test_indices = self.split.test_indices

        return DataLoaders(
            train=train_loader,
            validation=validation_loader,
            train_samples=len(self.train_dataset),
            validation_samples=len(self.validation_dataset),
            train_indices=self.split.train_indices,
            validation_indices=self.split.validation_indices,
            test=test_loader,
            test_samples=len(self.test_dataset) if self.test_dataset is not None else 0,
            test_indices=test_indices,
        )


def prepare_tabular_classification(
    frame: pd.DataFrame,
    *,
    target_column: str,
    validation_fraction: float = 0.2,
    test_fraction: float | None = None,
    seed: int = 42,
    split_strategy: SplitStrategy = "stratified",
    group_column: str | None = None,
    order_column: str | None = None,
    exclude_columns: Sequence[str] = (),
) -> PreparedTabularClassification:
    """Split, fit preprocessing on train only, and create tensor datasets.

    Numeric columns receive median imputation and standardization. Categorical
    columns receive most-frequent imputation and one-hot encoding. The encoder
    ignores categories first encountered at validation/inference time.

    Dense one-hot output is intentionally aimed at small/medium tabular data.
    High-cardinality data should use an embedding or sparse-data pipeline instead.
    """

    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    if not frame.columns.is_unique:
        raise ValueError("dataframe columns must be unique")
    if not all(isinstance(column, str) for column in frame.columns):
        raise TypeError("dataframe column names must be strings")
    if target_column not in frame.columns:
        raise ValueError(f"target column {target_column!r} was not found")
    if len(frame) < 2:
        raise ValueError("at least two rows are required")
    if frame[target_column].isna().any():
        raise ValueError("target labels must not contain missing values")

    excluded = set(exclude_columns)
    if target_column in excluded:
        raise ValueError("target_column must not appear in exclude_columns")
    for special_column in (group_column, order_column):
        if special_column is not None:
            if special_column not in frame.columns:
                raise ValueError(f"split column {special_column!r} was not found")
            excluded.add(special_column)

    if split_strategy == "group" and group_column is None:
        raise ValueError("group_column is required for a group split")
    if split_strategy == "chronological" and order_column is None:
        raise ValueError("order_column is required for a chronological split")
    if split_strategy == "group" and order_column is not None:
        raise ValueError("order_column cannot be combined with a group split")
    if split_strategy == "chronological" and group_column is not None:
        raise ValueError("group_column cannot be combined with a chronological split")

    unknown_exclusions = excluded.difference(frame.columns)
    if unknown_exclusions:
        raise ValueError(f"excluded columns were not found: {sorted(unknown_exclusions)}")

    feature_columns = tuple(
        column for column in frame.columns if column != target_column and column not in excluded
    )
    if not feature_columns:
        raise ValueError("at least one feature column is required")

    labels = frame[target_column].to_numpy()
    groups = frame[group_column].to_numpy() if group_column is not None else None
    order = frame[order_column].to_numpy() if order_column is not None else None
    if groups is not None and frame[group_column].isna().any():
        raise ValueError("group identifiers must not contain missing values")
    if order is not None and frame[order_column].isna().any():
        raise ValueError("chronological order values must not contain missing values")

    if test_fraction is None:
        split: DatasetSplit | DatasetPartitions = split_indices(
            len(frame),
            validation_fraction=validation_fraction,
            strategy=split_strategy,
            seed=seed,
            labels=labels if split_strategy == "stratified" else None,
            groups=groups if split_strategy == "group" else None,
            order=order if split_strategy == "chronological" else None,
        )
        test_indices: tuple[int, ...] | None = None
    else:
        partitions = split_train_validation_test_indices(
            len(frame),
            validation_fraction=validation_fraction,
            test_fraction=test_fraction,
            strategy=split_strategy,
            seed=seed,
            labels=labels if split_strategy == "stratified" else None,
            groups=groups if split_strategy == "group" else None,
            order=order if split_strategy == "chronological" else None,
        )
        split = partitions
        test_indices = partitions.test_indices

    feature_frame = frame.loc[:, feature_columns].copy()
    numeric_columns = tuple(
        str(column) for column in feature_frame.select_dtypes(include=["number"]).columns
    )
    categorical_columns = tuple(
        column for column in feature_columns if column not in numeric_columns
    )
    if not numeric_columns and not categorical_columns:
        raise ValueError("no supported numeric or categorical features were found")

    training_frame = feature_frame.iloc[list(split.train_indices)].copy()
    validation_frame = feature_frame.iloc[list(split.validation_indices)].copy()
    test_frame = feature_frame.iloc[list(test_indices)].copy() if test_indices is not None else None
    training_frame = _normalize_categorical_columns(training_frame, categorical_columns)
    validation_frame = _normalize_categorical_columns(validation_frame, categorical_columns)
    if test_frame is not None:
        test_frame = _normalize_categorical_columns(test_frame, categorical_columns)

    if numeric_columns:
        numeric_training = training_frame.loc[:, numeric_columns].to_numpy(
            dtype=np.float64,
            na_value=np.nan,
        )
        if np.isinf(numeric_training).any():
            raise ValueError("numeric features must not contain positive or negative infinity")
        if np.isnan(numeric_training).all(axis=0).any():
            raise ValueError("numeric columns cannot be entirely missing in the training split")

    for column in categorical_columns:
        if training_frame[column].isna().all():
            raise ValueError(
                f"categorical column {column!r} is entirely missing in the training split"
            )

    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if numeric_columns:
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("numeric", numeric_pipeline, list(numeric_columns)))
    if categorical_columns:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "onehot",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=False,
                        dtype=np.float32,
                    ),
                ),
            ]
        )
        transformers.append(("categorical", categorical_pipeline, list(categorical_columns)))

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )
    train_features_array = np.asarray(
        preprocessor.fit_transform(training_frame),
        dtype=np.float32,
    )
    validation_features_array = np.asarray(
        preprocessor.transform(validation_frame),
        dtype=np.float32,
    )
    test_features_array = (
        np.asarray(preprocessor.transform(test_frame), dtype=np.float32)
        if test_frame is not None
        else None
    )
    if not np.isfinite(train_features_array).all():
        raise ValueError("preprocessing produced non-finite training features")
    if not np.isfinite(validation_features_array).all():
        raise ValueError("preprocessing produced non-finite validation features")
    if test_features_array is not None and not np.isfinite(test_features_array).all():
        raise ValueError("preprocessing produced non-finite test features")

    label_encoder = LabelEncoder()
    train_labels = labels[list(split.train_indices)]
    validation_labels = labels[list(split.validation_indices)]
    test_labels = labels[list(test_indices)] if test_indices is not None else None
    train_targets_array = label_encoder.fit_transform(train_labels)
    if len(label_encoder.classes_) < 2:
        raise ValueError("the training split must contain at least two target classes")
    try:
        validation_targets_array = label_encoder.transform(validation_labels)
    except ValueError as error:
        raise ValueError(
            "validation split contains a target class absent from the training split; "
            "use a different split strategy or collect more examples"
        ) from error

    test_targets_array: np.ndarray | None = None
    if test_labels is not None:
        try:
            test_targets_array = label_encoder.transform(test_labels)
        except ValueError as error:
            raise ValueError(
                "test split contains a target class absent from the training split; "
                "use a different split strategy or collect more examples"
            ) from error

    transformed_feature_names = tuple(str(name) for name in preprocessor.get_feature_names_out())
    train_dataset = TensorClassificationDataset(
        torch.from_numpy(np.ascontiguousarray(train_features_array)),
        torch.from_numpy(train_targets_array.astype(np.int64, copy=False)),
    )
    validation_dataset = TensorClassificationDataset(
        torch.from_numpy(np.ascontiguousarray(validation_features_array)),
        torch.from_numpy(validation_targets_array.astype(np.int64, copy=False)),
    )

    test_dataset = (
        TensorClassificationDataset(
            torch.from_numpy(np.ascontiguousarray(test_features_array)),
            torch.from_numpy(test_targets_array.astype(np.int64, copy=False)),
        )
        if test_features_array is not None and test_targets_array is not None
        else None
    )

    return PreparedTabularClassification(
        train_dataset=train_dataset,
        validation_dataset=validation_dataset,
        split=split,
        preprocessor=preprocessor,
        label_encoder=label_encoder,
        feature_columns=feature_columns,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
        transformed_feature_names=transformed_feature_names,
        target_column=target_column,
        test_dataset=test_dataset,
        split_seed=seed,
        validation_fraction=validation_fraction,
        test_fraction=test_fraction,
    )


def load_tabular_classification_csv(
    path: str | Path,
    **kwargs: Any,
) -> PreparedTabularClassification:
    """Read a CSV, fingerprint its exact bytes, and prepare a classification split."""

    source_path = Path(path)
    if not source_path.is_file():
        raise FileNotFoundError(f"CSV file was not found: {source_path}")

    digest = hashlib.sha256()
    with source_path.open("rb") as source_file:
        for chunk in iter(lambda: source_file.read(1024 * 1024), b""):
            digest.update(chunk)

    frame = pd.read_csv(source_path)
    prepared = prepare_tabular_classification(frame, **kwargs)
    prepared.source_sha256 = digest.hexdigest()
    return prepared

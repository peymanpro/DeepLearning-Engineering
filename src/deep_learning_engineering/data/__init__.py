"""Dataset contracts and optional data-preparation integrations.

The core dataset and DataLoader utilities require PyTorch. Advanced splitting,
tabular preprocessing, and image processing are exposed lazily so importing
the core API does not implicitly install optional data dependencies.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from deep_learning_engineering.data.contracts import TensorClassificationDataset
from deep_learning_engineering.data.loading import DataLoaders, create_classification_loaders

if TYPE_CHECKING:
    from deep_learning_engineering.data.images import (
        ImageClassificationDataset,
        ImageDataLoaders,
        ImagePartitions,
        ImagePreprocessingContract,
        ImageTransformSet,
        PreparedImageClassification,
        find_exact_duplicate_groups,
    )
    from deep_learning_engineering.data.preprocessing_bundle import (
        CategoricalFeatureState,
        NumericFeatureState,
        TabularPreprocessingBundle,
    )
    from deep_learning_engineering.data.splitting import (
        DatasetPartitions,
        DatasetSplit,
        SplitStrategy,
    )
    from deep_learning_engineering.data.tabular import PreparedTabularClassification


_LAZY_EXPORTS = {
    "ImageClassificationDataset": (
        "deep_learning_engineering.data.images",
        "ImageClassificationDataset",
    ),
    "ImageDataLoaders": ("deep_learning_engineering.data.images", "ImageDataLoaders"),
    "ImagePartitions": ("deep_learning_engineering.data.images", "ImagePartitions"),
    "ImagePreprocessingContract": (
        "deep_learning_engineering.data.images",
        "ImagePreprocessingContract",
    ),
    "ImageTransformSet": ("deep_learning_engineering.data.images", "ImageTransformSet"),
    "find_exact_duplicate_groups": (
        "deep_learning_engineering.data.images",
        "find_exact_duplicate_groups",
    ),
    "PreparedImageClassification": (
        "deep_learning_engineering.data.images",
        "PreparedImageClassification",
    ),
    "build_resnet18_image_transforms": (
        "deep_learning_engineering.data.images",
        "build_resnet18_image_transforms",
    ),
    "prepare_image_classification": (
        "deep_learning_engineering.data.images",
        "prepare_image_classification",
    ),
    "split_image_indices": ("deep_learning_engineering.data.images", "split_image_indices"),
    "CategoricalFeatureState": (
        "deep_learning_engineering.data.preprocessing_bundle",
        "CategoricalFeatureState",
    ),
    "DatasetPartitions": ("deep_learning_engineering.data.splitting", "DatasetPartitions"),
    "DatasetSplit": ("deep_learning_engineering.data.splitting", "DatasetSplit"),
    "SplitStrategy": ("deep_learning_engineering.data.splitting", "SplitStrategy"),
    "split_indices": ("deep_learning_engineering.data.splitting", "split_indices"),
    "split_train_validation_test_indices": (
        "deep_learning_engineering.data.splitting",
        "split_train_validation_test_indices",
    ),
    "NumericFeatureState": (
        "deep_learning_engineering.data.preprocessing_bundle",
        "NumericFeatureState",
    ),
    "PreparedTabularClassification": (
        "deep_learning_engineering.data.tabular",
        "PreparedTabularClassification",
    ),
    "TabularPreprocessingBundle": (
        "deep_learning_engineering.data.preprocessing_bundle",
        "TabularPreprocessingBundle",
    ),
    "load_tabular_classification_csv": (
        "deep_learning_engineering.data.tabular",
        "load_tabular_classification_csv",
    ),
    "prepare_tabular_classification": (
        "deep_learning_engineering.data.tabular",
        "prepare_tabular_classification",
    ),
}


def __getattr__(name: str) -> Any:
    """Load optional data integrations only when their public names are requested."""

    try:
        module_name, attribute_name = _LAZY_EXPORTS[name]
    except KeyError as error:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from error

    from importlib import import_module

    module = import_module(module_name)
    value = getattr(module, attribute_name)
    globals()[name] = value
    return value


__all__ = [
    "CategoricalFeatureState",
    "DataLoaders",
    "DatasetPartitions",
    "DatasetSplit",
    "ImageClassificationDataset",
    "ImageDataLoaders",
    "ImagePartitions",
    "ImagePreprocessingContract",
    "ImageTransformSet",
    "NumericFeatureState",
    "PreparedImageClassification",
    "PreparedTabularClassification",
    "SplitStrategy",
    "TensorClassificationDataset",
    "TabularPreprocessingBundle",
    "build_resnet18_image_transforms",
    "create_classification_loaders",
    "find_exact_duplicate_groups",
    "load_tabular_classification_csv",
    "prepare_image_classification",
    "prepare_tabular_classification",
    "split_image_indices",
    "split_indices",
    "split_train_validation_test_indices",
]

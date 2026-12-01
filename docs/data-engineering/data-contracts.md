# Data Contracts and Loading

## Scope

The package provides two data paths: a validated in-memory tensor classification dataset and an optional CSV-to-tensor tabular classification pipeline. The tabular path supports random, stratified, group-aware, and chronological partitions. Preprocessing is fitted on training rows only. See [the tabular pipeline guide](tabular-pipeline.md) for its API and boundaries, including the safe JSON preprocessing bundle used for portable inference.

This is not a general-purpose distributed/streaming ingestion system. The current dense one-hot path is intended for small-to-medium tabular data, not very high-cardinality sparse features.

## Dataset contract

`TensorClassificationDataset` accepts:

- Features with shape `(sample_count, feature_count)`.
- Floating-point feature dtype.
- Targets with shape `(sample_count,)` and dtype `torch.int64`.
- CPU-resident tensors; device transfer happens in the training loop.
- Finite feature values and non-negative class identifiers.

The dataset rejects mismatched sample counts, invalid dimensions, unsupported dtypes, non-finite inputs, and GPU-resident tensors. It owns a snapshot of the supplied tensors so later caller mutations do not alter the dataset. It does not silently impute, normalize, cast, or remove samples.

## Split and loader contract

`create_classification_loaders` performs a seeded random train/validation split for IID map-style data. It records source indices and uses a separate seeded generator for training shuffle.

For more deliberate tabular partitioning:

- `split_indices` creates a two-way train/validation partition.
- `split_train_validation_test_indices` creates three disjoint partitions when a final holdout is required.
- Both helpers support random, stratified, group-aware, and chronological strategies.

`prepare_tabular_classification` accepts `test_fraction`. When omitted, it preserves the two-way train/validation behavior. When supplied, it creates `train_dataset`, `validation_dataset`, and `test_dataset`. The corresponding `DataLoaders.test` is optional and is `None` for two-way preparation.

The final test partition must remain outside model fitting, hyperparameter selection, early stopping, and threshold selection. Use validation data for those decisions; evaluate the test loader only after the modelling choices are fixed.

Group splitting keeps each group in one partition. Chronological splitting keeps equal order values together and maintains temporal order; this can shift partition sizes. These strategies prevent specific forms of leakage, but are not universal leakage detectors. Callers remain responsible for domain-specific boundaries such as patient, customer, device, site, household, or overlapping time windows.

## Example

```python
import torch

from deep_learning_engineering.data import (
    TensorClassificationDataset,
    create_classification_loaders,
)

features = torch.randn(500, 12)
targets = torch.randint(0, 3, (500,), dtype=torch.long)

dataset = TensorClassificationDataset(features, targets)
loaders = create_classification_loaders(
    dataset,
    batch_size=64,
    validation_fraction=0.2,
    seed=123,
)
```

This example creates tensors to demonstrate the core interface; it is not a real-world data ingestion recipe. Real projects should preserve dataset identity, preprocessing state, and split provenance alongside each experiment.

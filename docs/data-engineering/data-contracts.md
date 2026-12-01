# Data Contracts and Loading

## Scope

The package currently provides two data paths: a validated in-memory tensor classification dataset and an optional CSV-to-tensor tabular classification pipeline. The tabular path supports random, stratified, group-aware, and chronological train/validation splits, then fits preprocessing on training rows only. See [the tabular pipeline guide](tabular-pipeline.md) for its API and boundaries.

This is not a general-purpose distributed/streaming ingestion system. The current dense one-hot path is intended for small-to-medium tabular data, not very high-cardinality sparse features.

## Dataset contract

`TensorClassificationDataset` accepts:

- Features with shape `(sample_count, feature_count)`.
- Floating-point feature dtype.
- Targets with shape `(sample_count,)` and dtype `torch.int64`.
- CPU-resident tensors; device transfer happens in the training loop.
- Finite feature values and non-negative class identifiers.

The dataset rejects mismatched sample counts, invalid dimensions, unsupported dtypes, non-finite inputs, and GPU-resident tensors. It keeps contiguous tensor views for efficient batch access. It does not silently impute, normalize, cast, or remove samples.

## Split and loader contract

`create_classification_loaders` performs a seeded random split with a distinct validation subset and a separately seeded training shuffle generator. The returned `DataLoaders` object records the sample counts in both partitions.

The original create_classification_loaders helper is appropriate for IID map-style data. For tabular classification data requiring more careful partitions, use split_indices or prepare_tabular_classification. Neither path is a substitute for:

- Group-aware splits when observations from one entity must not cross partitions.
- Time-aware splits for temporal prediction.
- Stratified sampling when class representation must be controlled.
- Dataset-specific leakage checks and preprocessing fitted only on training data.

For those cases, callers must supply a domain-appropriate partition strategy. Do not select a split method solely for convenience.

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

This example creates tensors to demonstrate the interface; it is not a real-world data ingestion recipe. Real projects should preserve dataset identity, preprocessing state, and split provenance alongside each experiment.

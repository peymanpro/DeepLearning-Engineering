# Data Contracts and Loading

## Scope

The first data integration is a small, in-memory supervised classification path. It defines strict tensor contracts and deterministic train/validation loading. It is not a general-purpose ingestion system and does not claim to solve time-series, grouped, distributed, or streaming data partitioning.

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

The helper is appropriate for IID map-style data. It is not a substitute for:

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

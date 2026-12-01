# Tabular Classification Pipeline

## Purpose and supported scope

`prepare_tabular_classification` turns a pandas DataFrame into train/validation PyTorch datasets. `load_tabular_classification_csv` reads a local CSV and records a SHA-256 digest of the exact source file bytes.

The initial implementation is intended for small-to-medium dense tabular classification data with numeric and categorical columns. It does not provide distributed ingestion, streaming, sparse high-cardinality feature matrices, text tokenization, image decoding, or a final untouched test set.

## Split before fitting preprocessing

The order of operations is important:

1. Validate columns and target labels.
2. Generate train/validation row indices.
3. Fit imputers, scalers, and categorical encoders using only training rows.
4. Transform validation rows with the already fitted preprocessing object.
5. Encode targets using the mapping learned from the training partition.
6. Build CPU tensor datasets and PyTorch DataLoaders.

Numeric features use median imputation followed by standardization. Categorical features use most-frequent imputation and one-hot encoding with unknown categories ignored at validation/inference time. The dense encoding choice is intentional and should not be used indiscriminately for high-cardinality columns.

## Split strategies

- `stratified`: seeded random split that preserves class proportions. This is the default for IID classification.
- `group`: holds out entire groups so one group cannot appear in both partitions. The requested validation fraction applies to the number of unique groups, not necessarily the number of rows.
- `chronological`: sorts by a supplied order column and reserves the latest observations for validation.
- `random`: seeded random rows without class balancing.

The helper returns source row indices. Group and chronological splits prevent specific forms of leakage, but they do not detect every domain-specific relationship. For example, a medical, manufacturing, or customer dataset may require a more careful entity/time boundary.

## Example

```python
from deep_learning_engineering.data import load_tabular_classification_csv

prepared = load_tabular_classification_csv(
    "data/events.csv",
    target_column="outcome",
    split_strategy="group",
    group_column="customer_id",
    exclude_columns=("record_id",),
    validation_fraction=0.2,
    seed=123,
)

loaders = prepared.create_loaders(batch_size=64, seed=123)

# Train the model with loaders.train and loaders.validation.
# Save the model together with prepared.preprocessor, prepared.label_encoder,
# prepared.feature_columns, and prepared.source_sha256.
```

For temporal prediction, use `split_strategy="chronological"` and supply `order_column`. Do not use a random split when future observations must be predicted from past observations.

## Inference

Use the fitted objects from the training run:

```python
features = prepared.transform_features(inference_frame)
class_ids = model(features).argmax(dim=1)
original_labels = prepared.label_encoder.inverse_transform(class_ids.numpy())
```

Do not call `fit` on a new inference dataset. That would change feature scaling and category mappings relative to the trained model. Persist the preprocessor and label encoder beside the model artifact (for example with joblib), and validate their versions when loading.

## Provenance and limitations

For CSV input, `source_sha256` fingerprints the exact bytes read from disk. The split records source row positions, but the caller must preserve the original source or a stable row identifier to make those positions interpretable later.

Target classes that are absent from the training split are rejected rather than silently encoded. Missing targets, all-missing training feature columns, infinite numeric values, and invalid split metadata are also rejected.

Preprocessing state is not automatically stored in a model checkpoint. Package the fitted preprocessor, label encoder, feature schema, source digest, and model weights together in the experiment artifact. A future artifact/experiment layer can standardize that bundle.

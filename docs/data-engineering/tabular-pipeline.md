# Tabular Classification Pipeline

## Purpose and supported scope

`prepare_tabular_classification` turns a pandas DataFrame into train/validation PyTorch datasets, with an optional final test dataset. `load_tabular_classification_csv` reads a local CSV and records a SHA-256 digest of the exact source file bytes.

The initial implementation is intended for small-to-medium dense tabular classification data with numeric and categorical columns. It does not provide distributed ingestion, streaming, sparse high-cardinality feature matrices, text tokenization, or image decoding.

## Split before fitting preprocessing

The order of operations is important:

1. Validate columns and target labels.
2. Generate disjoint train/validation indices, and final test indices when requested.
3. Fit imputers, scalers, and categorical encoders using only training rows.
4. Transform validation and test rows with the already fitted preprocessing object.
5. Encode all targets using the mapping learned from the training partition.
6. Build CPU tensor datasets and PyTorch DataLoaders.

Numeric features use median imputation followed by standardization. Categorical features use most-frequent imputation and one-hot encoding with unknown categories ignored at validation/test/inference time. The dense encoding choice is intentional and should not be used indiscriminately for high-cardinality columns.

## Split strategies

- `stratified`: seeded random partitions that preserve class proportions. This is the default for IID classification.
- `group`: holds out entire groups so one group cannot appear in more than one partition. The requested fractions apply to the number of unique groups, not necessarily the number of rows when groups have unequal sizes.
- `chronological`: sorts by a supplied order column, then reserves the latest observations for test and the preceding observations for validation.
- `random`: seeded random rows without class balancing.

For the three-way path, pass both `validation_fraction` and `test_fraction`. Both fractions are measured against the complete dataset; the remainder is used for training. Integer partition sizes are rounded up for validation and test. Stratified partitions require enough examples of every class to represent all three partitions.

The helper returns source row indices. Group and chronological splits prevent specific forms of leakage, but they do not detect every domain-specific relationship. A medical, manufacturing, or customer dataset may require a stricter entity/time boundary.

## Example: final holdout test set

```python
from deep_learning_engineering.data import load_tabular_classification_csv

prepared = load_tabular_classification_csv(
    "data/events.csv",
    target_column="outcome",
    split_strategy="group",
    group_column="customer_id",
    exclude_columns=("record_id",),
    validation_fraction=0.15,
    test_fraction=0.15,
    seed=123,
)

loaders = prepared.create_loaders(batch_size=64, seed=123)
assert loaders.test is not None

# Fit and select the model using train/validation only.
# Evaluate once on loaders.test after model choices are fixed.
```

For temporal prediction, use `split_strategy="chronological"` and supply `order_column`. Equal order/timestamp values are kept together rather than divided across a partition boundary; as a result, realized partition sizes can differ from the requested fractions. If the boundary cannot produce three non-empty partitions without splitting equal timestamps, preparation fails explicitly. Do not use a random split when future observations must be predicted from past observations.

## Portable preprocessing and inference

The fitted tabular transform can be exported into a JSON-only bundle. This preserves exactly the numeric and categorical state learned from the training partition without serializing executable sklearn estimator objects:

```python
from deep_learning_engineering.data import TabularPreprocessingBundle

bundle = prepared.to_preprocessing_bundle()
bundle.save_json("artifacts/customer-churn.preprocessing.json")

# This can run in a separate inference process with the tabular extra installed.
restored_bundle = TabularPreprocessingBundle.load_json(
    "artifacts/customer-churn.preprocessing.json"
)
features = restored_bundle.transform_features(inference_frame)
class_ids = model(features).argmax(dim=1).cpu().tolist()
original_labels = restored_bundle.decode_predictions(class_ids)
```

The bundle records the input feature columns, transformed feature order, train-fitted numeric medians and scaler statistics, categorical imputation values and One-Hot vocabularies, target-label order, source CSV fingerprint when available, schema version, and a canonical SHA-256 fingerprint. The JSON is atomically written and strictly validated on load.

Unknown categorical values produce an all-zero one-hot block, matching the training pipeline's `handle_unknown="ignore"` behavior. Missing numeric/categorical values use the saved train-fitted imputation values. Do not fit a new preprocessor on inference data.

The configuration-driven experiment runner embeds this bundle in the model artifact metadata, so its selected weights and fitted tabular transform travel together. See [model artifacts](../deployment/model-artifacts.md).

## Provenance and limitations

For CSV input, `source_sha256` fingerprints the exact bytes read from disk. The split records source row positions, but the caller must preserve the original source or a stable row identifier to make those positions interpretable later.

Target classes that are absent from the training split are rejected rather than silently encoded. Missing targets, all-missing training feature columns, infinite numeric values, and invalid split metadata are also rejected.

The portable JSON bundle supports only the project's current numeric median-imputation/standardization and categorical most-frequent-imputation/dense-One-Hot pipeline. It does not serialize arbitrary custom sklearn transformers, feature selectors, sparse/high-cardinality encoders, image/text transforms, or distributed data pipelines. Its inference implementation uses pandas, NumPy, and PyTorch; sklearn is not required to apply the already-fitted bundle.

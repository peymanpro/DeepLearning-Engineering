# ADR 0006: JSON-only portable tabular preprocessing bundle

- Status: Accepted
- Date: 2026-12-02
- Decision owners: Project maintainers

## Context

The configuration-driven experiment runner saved model weights and JSON metadata, but the fitted scikit-learn imputer, scaler, categorical vocabulary, and LabelEncoder were not part of the inference artifact. Re-fitting preprocessing on inference data is incorrect because it changes feature scaling and category mappings.

The direct alternative—serializing the fitted sklearn pipeline with pickle or joblib—would preserve sklearn objects, but those formats deserialize executable Python object graphs. The official scikit-learn persistence guidance warns that pickle-based formats can execute arbitrary code when loading and that persisted estimators are not supported across arbitrary scikit-learn versions. ONNX can provide a separate inference runtime, but it does not support every estimator or every custom pipeline pattern. See [scikit-learn model persistence](https://scikit-learn.org/stable/model_persistence.html).

## Decision

1. Export only the fitted state used by this project's supported tabular transformation path:
   - Numeric median imputation values.
   - StandardScaler means and scales.
   - Categorical most-frequent imputation values.
   - OneHotEncoder category vocabularies and unknown-category behavior.
   - Original input column order, transformed feature names, and target class-label order.
2. Store this state as strict, schema-versioned JSON primitives.
3. Implement a small inference-only transform that consumes this state; do not deserialize sklearn estimator instances.
4. Include the bundle and its SHA-256 fingerprint in the versioned model artifact metadata produced by the experiment runner.
5. Keep the low-level generic model-artifact writer independent of sklearn and preprocessing. Callers outside the tabular runner must supply their own metadata contracts.
6. Reject unsupported target label types when exporting a portable bundle rather than silently coercing them.
7. Do not add a runtime serialization dependency. Continue using sklearn for fitting and use the explicit bundle for the inference transform.

## Consequences

### Positive

- Model weights, architecture information, preprocessing state, target encoding, and data provenance can be handed off as one inference artifact.
- The JSON bundle cannot execute Python constructors or arbitrary functions during deserialization.
- The bundle is inspectable, diffable, schema-versioned, fingerprinted, and independent of pickled sklearn internals.
- The saved state is sufficient to reproduce the project's current supported numeric/categorical tabular preprocessing.
- Tests compare bundle output with the original fitted sklearn pipeline on missing values and unseen categories.

### Limitations

- This contract covers numeric median imputation + standard scaling and categorical most-frequent imputation + dense one-hot encoding only.
- It does not serialize custom sklearn transformers, feature selection, text/image preprocessing, sparse high-cardinality encodings, or arbitrary pipelines.
- Dense one-hot output remains intended for small-to-medium tabular data.
- The inference transform depends on the project's tabular runtime stack (pandas, NumPy, and PyTorch), but it does not need sklearn to reconstruct fitted estimator objects.
- A bundle schema change requires an explicit version increment and migration policy.
- ONNX export and sandboxed inference remain separate future deployment work.

## Validation

- Bundle JSON round-trip and atomic file persistence.
- Unknown schema/keys, invalid statistics, and duplicate categories are rejected.
- Bundle numeric and categorical outputs are compared against the fitted sklearn pipeline.
- The integration test restores the bundle from the same model artifact as the selected PyTorch weights and verifies equivalent transformed features and label encoding.

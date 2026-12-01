# ADR 0005: Versioned experiment configuration and tabular runner

- Status: Accepted
- Date: 2026-12-02
- Decision owners: Project maintainers

## Context

The repository already has reusable PyTorch training, split-aware tabular preparation, checkpointing, model artifact serialization, runtime metadata, and an optional MLflow adapter. These components could be composed manually, but each experiment would otherwise repeat configuration parsing, seed setup, validation-based model selection, final test evaluation, and artifact logging.

A new orchestration layer must not duplicate PyTorch training functionality, make MLflow mandatory, or expose the final test partition to training and model selection.

## Decision

1. Introduce a versioned `ExperimentConfig` dataclass with a strict JSON representation and schema version.
2. Persist configuration JSON atomically using the Python standard library. Deeply freeze nested model configuration after validation.
3. Keep the experiment seed separate from the data split seed and validate that the prepared partitions match the saved configuration.
4. Use a caller-supplied model factory. Invoke it only after the configured random generators have been seeded.
5. Compose the existing `Trainer`, optimizer APIs, metadata capture, and versioned model artifact writer.
6. Select model weights using minimum validation loss. Restore the selected weights before evaluating the final test loader exactly once.
7. Make MLflow tracking optional and integrate through the existing adapter and run context.
8. Keep the first runner limited to tabular multiclass classification. Do not introduce Hydra, Optuna, or a new runtime dependency until multi-run configuration or tuning has a measured use case.

## Consequences

### Positive

- Experiment parameters can be reviewed, diffed, stored, and reconstructed from a stable schema.
- The model construction step is covered by the experiment seed.
- Model selection and final test evaluation have an explicit, testable order.
- The existing model artifact format and MLflow integration are reused.
- The core path remains free of a mandatory tracking server.

### Limitations

- Configuration schema changes require explicit versioning and migration policy.
- The runner currently uses a fixed epoch budget and minimum validation loss; early stopping, scheduler policy, and multi-run search remain future work.
- The runner is single-process and supports tabular multiclass classification only.
- The model artifact stores model weights and JSON metadata, not the fitted scikit-learn preprocessor or label encoder. A separate safe, versioned preprocessing bundle is still required for portable tabular inference.
- Code revision is caller-supplied rather than automatically discovered.

## Validation

The implementation is covered by JSON configuration round-trip and validation tests, CPU end-to-end train/validation/test evaluation, model artifact round-trip, split-provenance checks, and an MLflow adapter integration test using an in-memory fake module.

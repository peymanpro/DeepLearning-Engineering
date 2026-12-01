# MLflow Tracking Integration

## Purpose

MLflow Tracking stores experiment runs, parameters, metrics, and artifacts. The project provides a small adapter so the training engine can emit epoch records to MLflow without depending on an MLflow server or importing MLflow in users who do not install the optional tracking extra. MLflow's tracking concepts and fluent API are documented in the [official Tracking documentation](https://mlflow.org/docs/latest/tracking/).

## Installation

```bash
python -m pip install -e ".[pytorch,tracking]"
```

Start a local tracking UI/server separately when interactive experiment browsing is required. The adapter can also target a remote tracking URI.

## Usage

```python
from deep_learning_engineering.experiments import MLflowTracker

tracker = MLflowTracker(
    experiment_name="tabular-baselines",
    tracking_uri="http://localhost:5000",
)

from deep_learning_engineering.experiments import capture_experiment_metadata

metadata = capture_experiment_metadata(
    seed=42,
    device="cpu",
    dataset_fingerprint=prepared.source_sha256,
    split_strategy="stratified",
    train_indices=prepared.split.train_indices,
    validation_indices=prepared.split.validation_indices,
    config=experiment_config,
    code_revision="<git-commit-sha>",
)

with tracker.start_run(run_name="mlp-seed-42", tags={"model": "mlp"}) as run:
    run.log_params({"learning_rate": 0.001, "batch_size": 64, "seed": 42})
    run.log_dict(experiment_config, artifact_file="config.json")
    run.log_dict(metadata, artifact_file="runtime-metadata.json")
    history = trainer.fit(
        train_loader,
        validation_loader,
        epochs=20,
        on_epoch_end=run.log_epoch,
    )
    run.log_artifact("artifacts/latest.pt", artifact_path="checkpoints")
```

The callback maps training/validation loss, accuracy when available, sample and batch counts, and learning rate to step-indexed metrics. For the supported tabular classification workflow, see [the configuration-driven experiment runner](configuration-and-runner.md). It owns best-validation-checkpoint selection, one final test evaluation, model artifact creation, and optional tracking of the complete run. The lower-level adapter remains available when callers need direct control.

## API boundaries

- MLflow is imported only when MLflowTracker is constructed.
- The adapter uses the MLflow fluent tracking API; it requires an active run context before logging.
- Parameter values must be scalar-like. Structured configuration belongs in JSON artifacts using log_dict.
- Metrics must be finite scalar values and have a non-negative step.
- A run is marked FINISHED on normal context exit and FAILED when an exception escapes the context.
- File artifacts must exist locally; artifact paths are relative to the run.

## Concurrency and operating model

The MLflow fluent API manages process-global active runs and is not thread-safe. Do not use this adapter concurrently from multiple training threads. For parallel workers or distributed training, use a centralized rank-zero logging policy or MLflow's lower-level client with explicit run IDs and concurrency controls. Do not allow every distributed rank to write the same epoch metrics.

## Reproducibility expectations

Logging a metric is not sufficient to reproduce an experiment. Use capture_experiment_metadata to capture the runtime, versions, device, deterministic settings, seed, dataset fingerprint, and a digest of the train/validation row indices. Also log the full experiment configuration, preprocessing state, code revision, and model/checkpoint artifacts. The split digest is not a substitute for retaining the actual source-row mapping. Store secrets and credentials outside run parameters and artifacts.
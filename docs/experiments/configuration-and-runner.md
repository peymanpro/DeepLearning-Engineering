# Experiment Configuration and Runner

## Scope

The current runner is a controlled, single-process workflow for tabular multiclass classification. It composes the existing tabular data preparation, PyTorch Trainer, model artifact format, reproducibility helpers, and optional MLflow adapter.

It is deliberately narrower than a general workflow engine. It does not yet orchestrate image/sequence datasets, distributed trials, hyperparameter search, early stopping, or scheduler policies.

## Experiment configuration

`ExperimentConfig` is a validated, schema-versioned Python dataclass. Its JSON representation includes:

- Experiment identity and model architecture identifier.
- JSON-compatible model-construction parameters.
- Epochs, batch size, optimizer, learning rate, weight decay, and momentum.
- Training seed, split seed, partition strategy, and validation/test fractions.
- Device, precision, gradient clipping, accumulation, and deterministic-algorithm controls.

Configuration files are written atomically:

```python
from deep_learning_engineering.experiments import ExperimentConfig

config = ExperimentConfig(
    name="customer-churn-mlp",
    architecture="mlp-classifier",
    model_config={
        "input_dim": 24,
        "hidden_dims": [128, 64],
        "num_classes": 2,
    },
    epochs=30,
    batch_size=64,
    learning_rate=0.001,
    optimizer="adamw",
    seed=42,
    split_seed=42,
    split_strategy="stratified",
    validation_fraction=0.15,
    test_fraction=0.15,
    device="cpu",
)

config.save_json("configs/customer-churn-mlp.json")
loaded_config = ExperimentConfig.load_json("configs/customer-churn-mlp.json")
```

The schema version is currently `1`. The loader rejects unknown versions and unknown fields rather than silently ignoring them. Model configuration is detached from caller-owned objects and exposed as a deeply read-only mapping; `to_dict()` returns a regular JSON-compatible copy.

The training seed controls model initialization and training randomness. The split seed is separate because the data partition is prepared before the runner starts. Keep both values in the saved configuration and use the same split seed when preparing the dataset.

## Prepare data and execute

```python
from deep_learning_engineering.data import load_tabular_classification_csv
from deep_learning_engineering.experiments import (
    run_tabular_classification_experiment,
)
from deep_learning_engineering.models import MLPClassifier

prepared = load_tabular_classification_csv(
    "data/customer-churn.csv",
    target_column="churn",
    split_strategy=config.split_strategy,
    validation_fraction=config.validation_fraction,
    test_fraction=config.test_fraction,
    seed=config.split_seed,
    exclude_columns=("customer_id",),
)


def build_model(model_config):
    return MLPClassifier(
        input_dim=model_config["input_dim"],
        hidden_dims=model_config["hidden_dims"],
        num_classes=model_config["num_classes"],
    )


result = run_tabular_classification_experiment(
    prepared,
    loaded_config,
    model_factory=build_model,
    artifact_path="artifacts/customer-churn-mlp.pt",
    code_revision="your-git-commit-sha",
)

print(result.selected_epoch)
print(result.validation_metrics)
print(result.test_metrics)
print(result.artifact_path)
```

The runner validates that the prepared data's split strategy, split seed, and partition fractions match the experiment configuration. The model factory is called only after random generators have been seeded. The factory must return a PyTorch module that accepts the prepared feature tensor and emits class logits compatible with `CrossEntropyLoss`. Its architecture identifier and JSON model configuration must describe the same model.

## Model selection and final evaluation

The runner uses a fixed epoch budget:

1. Train on the train loader.
2. Measure validation metrics at each epoch.
3. Snapshot the model state whenever validation loss improves.
4. Restore the state with the lowest validation loss.
5. Evaluate the final test loader once, after model selection.
6. Save the selected model weights and run metadata as an inference artifact.

The test loader is not passed to `Trainer.fit`. It is never used to choose an epoch or tune parameters. The runner does not implement early stopping; it completes the configured epochs and selects the best validation checkpoint afterward.

The selected model artifact records the architecture identifier, model configuration, experiment configuration, runtime and dataset provenance, selected epoch, validation measurements, final test measurements, and the portable JSON preprocessing bundle.

## Restore an artifact for inference

The application constructs the architecture explicitly. It then loads the weights and reconstructs the preprocessing contract from the artifact's JSON metadata:

```python
import torch

from deep_learning_engineering.data import TabularPreprocessingBundle
from deep_learning_engineering.models import MLPClassifier
from deep_learning_engineering.serving import load_model_artifact

model = MLPClassifier(input_dim=4, hidden_dims=(128, 64), num_classes=2)
artifact = load_model_artifact(
    "artifacts/customer-churn-mlp.pt",
    model=model,
    expected_architecture="mlp-classifier",
)
bundle = TabularPreprocessingBundle.from_dict(
    artifact.metadata["preprocessing"]["bundle"]
)

model.eval()
with torch.inference_mode():
    features = bundle.transform_features(inference_frame)
    class_indices = model(features).argmax(dim=1).cpu().tolist()
    predicted_labels = bundle.decode_predictions(class_indices)
```

The bundle preserves the training-time numeric imputation/scaling values, categorical vocabularies, feature order, class-label order, CSV source SHA-256 when available, schema version, and its own canonical SHA-256 fingerprint. It is JSON-only state: no sklearn estimators, pickle payloads, or executable constructors are loaded. This contract intentionally supports only the current dense numeric/categorical tabular preprocessing path.

## Optional MLflow tracking

```python
from deep_learning_engineering.experiments import MLflowTracker

tracker = MLflowTracker(
    experiment_name="customer-churn",
    tracking_uri="http://localhost:5000",
)

result = run_tabular_classification_experiment(
    prepared,
    loaded_config,
    model_factory=build_model,
    artifact_path="artifacts/customer-churn-mlp.pt",
    tracker=tracker,
    code_revision="your-git-commit-sha",
)
```

When a tracker is supplied, the runner logs scalar configuration parameters, the complete JSON configuration, runtime and split provenance, epoch-level train/validation metrics, the selected validation metrics, final test metrics, and the saved model artifact. A failed run is marked failed by the MLflow context manager.

The MLflow fluent API is process-global and is not designed for concurrent training threads. For parallel/distributed execution, use an explicit single-writer policy or a lower-level tracking client with run IDs.

## Reproducibility and boundaries

- `seed_everything` seeds Python, NumPy when available, and PyTorch. It also explicitly sets deterministic-algorithm and cuDNN benchmark flags for each run. Deterministic operations can be slower or unavailable for some kernels.
- Dataset source SHA-256 is present when the prepared object came from the CSV loader. In-memory DataFrames still receive a split-index fingerprint but do not have a source-file fingerprint.
- Train, validation, and test source indices are represented by counts and a SHA-256 digest in the experiment metadata. Keep the original data and stable row identifiers if the actual row mapping must be reconstructed.
- `code_revision` is caller-supplied. The runner does not silently guess the current Git commit.
- The bundle covers only numeric median imputation/standardization and categorical most-frequent imputation/dense One-Hot. Arbitrary custom transformers and high-cardinality sparse/text/image pipelines are not silently coerced into this format.
- The current runner is single-process. It does not claim distributed determinism or benchmark performance.

See [MLflow tracking](mlflow-tracking.md), [model artifacts](../deployment/model-artifacts.md), and the [implementation roadmap](../implementation-roadmap.md) for current boundaries and remaining work.

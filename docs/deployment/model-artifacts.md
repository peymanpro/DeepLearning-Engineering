# Model Artifacts

## Training checkpoint vs inference artifact

A training checkpoint and an inference artifact serve different lifecycle needs:

- Training checkpoints contain model, optimizer, scheduler, and random-number-generator state required to resume optimization.
- Inference artifacts contain model weights, an architecture identifier, model-construction configuration, and JSON-compatible provenance metadata.

Do not publish an optimizer checkpoint as the only model deliverable. Conversely, do not expect an inference artifact to restore an interrupted training run.

## Save an artifact

```python
from deep_learning_engineering.serving import save_model_artifact

save_model_artifact(
    "artifacts/classifier.pt",
    model=model,
    architecture="mlp-classifier",
    model_config={
        "input_dim": 12,
        "hidden_dims": [128, 64],
        "num_classes": 3,
    },
    metadata={
        "dataset_sha256": prepared.source_sha256,
        "seed": 42,
        "validation_accuracy": 0.94,
    },
)
```

The artifact is written to a temporary file in the destination directory and atomically replaced into place after serialization. The metadata is JSON-validated and cannot contain arbitrary Python objects.

## Load an artifact

```python
from deep_learning_engineering.models import MLPClassifier
from deep_learning_engineering.serving import load_model_artifact

model = MLPClassifier(input_dim=12, hidden_dims=(128, 64), num_classes=3)
artifact = load_model_artifact(
    "artifacts/classifier.pt",
    model=model,
    expected_architecture="mlp-classifier",
    map_location="cpu",
)
model.eval()
```

The application constructs the architecture explicitly. The loader does not dynamically import classes or execute constructors based on metadata. This keeps architecture selection under application control.

## Preprocessing and label encoders

The initial artifact contract stores JSON metadata and the model state dictionary. It does not automatically serialize fitted scikit-learn preprocessors or label encoders. Persist preprocessing state as a separately versioned artifact in a controlled, trusted environment and include its identity/version in metadata. Joblib/pickle-based objects must never be loaded from untrusted sources.

## Trust and compatibility

The loader uses torch.load with weights_only=True and expects a trusted artifact. Restricted loading reduces the attack surface of arbitrary pickle deserialization, but it does not make untrusted model files inherently safe. Validate source, file integrity, model architecture, preprocessing schema, library versions, and input contracts before deployment.

Artifact format versioning is independent of model architecture versioning. A format migration should preserve the original artifact read path or provide a tested conversion utility.
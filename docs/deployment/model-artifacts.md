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

## Portable tabular preprocessing

The configuration-driven tabular experiment runner embeds a versioned `TabularPreprocessingBundle` in the model artifact's JSON metadata. The bundle preserves:

- Original feature column names and the transformed feature order.
- Numeric median-imputation values and fitted StandardScaler mean/scale values.
- Categorical imputation values and the fitted OneHotEncoder vocabularies.
- Target class labels and their exact integer encoding order.
- The CSV source SHA-256 when the input came from the CSV loader.

The bundle is data-only JSON. It does not serialize sklearn estimator instances, Python functions, or pickle/joblib payloads. Its own schema version and SHA-256 fingerprint are recorded beside the bundle. This is intentionally scoped to the project's supported numeric/categorical tabular preprocessing pipeline.

Load the model and reconstruct the preprocessing contract explicitly:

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
bundle = TabularPreprocessingBundle.from_dict(artifact.metadata["preprocessing"]["bundle"])

model.eval()
with torch.inference_mode():
    features = bundle.transform_features(inference_frame)
    class_indices = model(features).argmax(dim=1).cpu().tolist()
    predicted_labels = bundle.decode_predictions(class_indices)
```

The feature frame must contain the original training feature columns. Unknown categorical values are ignored by producing all-zero values for that categorical one-hot block, matching the training pipeline's `handle_unknown="ignore"` behavior. Missing numeric/categorical values use the train-fitted imputation values. The target label mapping is restored without re-fitting.

The lower-level `save_model_artifact` API remains model-agnostic: callers that bypass the experiment runner must explicitly supply any preprocessing metadata required by their own inference contract.

Do not use pickle/joblib files from untrusted sources. Python's pickle-based persistence formats can execute arbitrary code during loading; the project's JSON bundle avoids deserializing executable estimator objects. See the [scikit-learn model persistence guidance](https://scikit-learn.org/stable/model_persistence.html) for the persistence trade-offs and limitations of ONNX, skops, pickle, and joblib.

## Trust and compatibility

The loader uses torch.load with weights_only=True and expects a trusted artifact. Restricted loading reduces the attack surface of arbitrary pickle deserialization, but it does not make untrusted model files inherently safe. Validate source, file integrity, model architecture, preprocessing schema, library versions, and input contracts before deployment.

Artifact format versioning is independent of model architecture versioning. A format migration should preserve the original artifact read path or provide a tested conversion utility.


## Image preprocessing metadata

For ResNet-18 image models, the artifact metadata must include the exact image preprocessing contract used to produce model inputs. The contract is data-only JSON and can be created through the image data module:

```python
from deep_learning_engineering.data import build_resnet18_image_transforms
from deep_learning_engineering.models import ResNet18Classifier
from deep_learning_engineering.serving import save_model_artifact

transforms = build_resnet18_image_transforms(weights="DEFAULT")
model = ResNet18Classifier(num_classes=5, pretrained=True)

save_model_artifact(
    "artifacts/image-classifier.pt",
    model=model,
    architecture="resnet18",
    model_config={"num_classes": 5, "pretrained": True},
    metadata={
        "image_preprocessing": transforms.contract.to_dict(),
        "image_preprocessing_sha256": transforms.contract.fingerprint,
        "weights_identifier": model.weights_identifier,
    },
)
```

At inference, reconstruct the matching evaluation transform from the recorded weight identifier and verify its contract fingerprint before accepting image tensors. The top-level `weights_identifier` is the unqualified TorchVision member name emitted by `ResNet18Classifier` (for example, `IMAGENET1K_V1`); the preprocessing contract stores the qualified form (for example, `ResNet18_Weights.IMAGENET1K_V1`). The image serving adapter validates the artifact's recorded provenance against the preprocessing contract rather than inspecting the inference model constructor. Reconstruct the architecture with `pretrained=False`, load the saved state dictionary, and use the recorded identifier to rebuild the evaluation transform; this avoids an unnecessary pretrained-weight download during model reconstruction. Do not silently substitute ImageNet normalization, a crop size, or resize policy when the artifact specifies a different transform. If the recorded pretrained weights or transform preset are unavailable or have changed, fail closed or use a reviewed compatibility migration.

The `create_classification_app` factory remains the tabular/vector endpoint. Separate optional FastAPI factories now handle padded variable-length sequences and artifact-bound RGB image batches; see [Sequence and Image Inference Adapters](sequence-and-image-serving.md) for request schemas, limits, examples, and deployment responsibilities. These are application-level inference adapters, not complete production gateways.

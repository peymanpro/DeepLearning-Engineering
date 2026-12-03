# Sequence and Image Inference Adapters

## Scope

The serving package exposes three separate FastAPI application factories:

- `create_classification_app` for preprocessed tabular/vector inputs.
- `create_sequence_classification_app` for padded batches with explicit valid sequence lengths.
- `create_image_classification_app` for RGB file payloads transformed under an artifact-bound preprocessing contract.

Each factory receives an already constructed model instance. Artifact metadata never chooses or dynamically imports a Python class. Construct the expected model in application startup code, load its trusted state dictionary, validate the artifact metadata, and only then create the application.

Install the optional serving and model dependencies:

```bash
python -m pip install -e ".[pytorch,serving,vision]"
```

## Sequence inference

The sequence adapter matches the structured model-input contract used by the training engine. A request contains a dense padded tensor and one valid length per sample:

```python
from deep_learning_engineering.models import RecurrentSequenceClassifier
from deep_learning_engineering.serving import create_sequence_classification_app

model = RecurrentSequenceClassifier(
    input_size=8,
    hidden_size=64,
    num_classes=4,
    cell="gru",
    bidirectional=True,
)
# Load a trusted state_dict artifact before creating the app.
app = create_sequence_classification_app(
    model,
    input_size=8,
    class_names=("class-a", "class-b", "class-c", "class-d"),
    device="cpu",
    max_batch_size=32,
    max_sequence_length=512,
)
```

A JSON request to `POST /v1/predict` has the following shape:

```json
{
  "sequences": [
    [[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
     [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
     [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]
  ],
  "lengths": [2]
}
```

The `lengths` vector is passed to the model as keyword input. If omitted, every timestep is considered valid. All sequences in one JSON batch must share the same padded time dimension and feature width. Length values must be integers between one and the padded time size.

The adapter enforces maximum batch size, maximum padded time steps, total tensor element count, exact per-timestep feature width, finite values, and output class shape. It does not infer a padding convention or silently trim sequences.

The example uses a recurrent classifier. The same adapter can call another model that accepts `forward(sequences, lengths=...)`, such as the repository Transformer sequence classifier.

## Image inference

Image inference requires the model and transform to agree with the preprocessing metadata stored in the model artifact. The app factory rejects startup when the recorded preprocessing JSON, SHA-256 fingerprint, or pretrained-weight identifier differs from the artifact metadata and evaluation transform. The weight identifier is checked against the provenance recorded in the artifact, not against the inference model constructor: reconstructing a trained model with `pretrained=False` is supported and avoids an unnecessary network download before loading the saved state dictionary. Preserve the top-level `weights_identifier` metadata field emitted by `ResNet18Classifier` (for example, `IMAGENET1K_V1`); the preprocessing contract stores its qualified form (for example, `ResNet18_Weights.IMAGENET1K_V1`), which the adapter normalizes before comparison.

```python
from deep_learning_engineering.data import build_resnet18_image_transforms
from deep_learning_engineering.models import ResNet18Classifier
from deep_learning_engineering.serving import (
    create_image_classification_app,
    load_model_artifact,
)

transforms = build_resnet18_image_transforms(weights=None, image_size=224, augment=False)
model = ResNet18Classifier(num_classes=5, pretrained=False)
artifact = load_model_artifact(
    "artifacts/image-classifier.pt",
    model=model,
    expected_architecture="resnet18",
    map_location="cpu",
)

app = create_image_classification_app(
    model,
    class_names=("one", "two", "three", "four", "five"),
    transforms=transforms,
    artifact_metadata=artifact.metadata,
    device="cpu",
)
```

The example requires the artifact to contain `image_preprocessing` and `image_preprocessing_sha256` metadata created from the same `ImageTransformSet.contract`. For pretrained ResNet-18 models, the metadata must also match the model's declared weight identifier.

The image endpoint accepts a batch of plain base64-encoded PNG, JPEG, or WebP images. It decodes each image, rejects animated or unreadable files, converts accepted inputs to RGB, and invokes the deterministic inference transform only. It does not use stochastic training augmentation. All transformed tensors in one request must share the same CHW tensor shape.

The application enforces:
- Maximum image batch size.
- Maximum encoded and decoded size per image.
- Maximum pixel count per image.
- Supported input formats and one frame per image.
- RGB/CHW, floating-point, CPU transform output and finite-value checks.
- Model output class shape and finite logits.

## Common response contract

Both adapters return the existing `PredictionResponse` shape:

- `predicted_indices`: model class indices.
- `predicted_labels`: labels supplied by the application.
- `probabilities`: per-class softmax probabilities.

Both expose `GET /health` with the declared input limits and non-sensitive model/runtime metadata.

## Operational boundary and security

These are application-level inference adapters, not complete public production services. Before deployment, configure authentication/authorization, TLS, request-body size limits, rate limits, concurrency controls, timeouts, structured logs, metrics/tracing, and readiness policy in the ASGI server or reverse proxy. The image adapter's per-image checks happen after the ASGI layer has accepted the JSON body; they do not replace a raw HTTP body-size limit at the gateway.

Do not deserialize artifacts selected by a request. Construct the model explicitly from trusted application configuration, load a trusted artifact with the restricted weights-only loader, compare architecture and preprocessing metadata, then expose the app. Avoid returning internal file paths or raw request values in errors.

The sequence adapter receives numeric arrays rather than a serialized arbitrary Python object. The image adapter decodes only explicit supported formats and enforces a decoded-pixel budget before applying transforms. Neither adapter performs user authentication or authorization.

## Testing

The CPU integration suite uses synthetic local sequence data and generated RGB images. It checks valid inference, padded sequence lengths, malformed shapes and lengths, image preprocessing metadata mismatch, invalid Base64, image size/pixel limits, probability output, and health responses. The tests do not download MNIST, external images, or pretrained model weights.

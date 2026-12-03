# FastAPI Inference Adapter

## Purpose and boundary

The optional FastAPI adapter exposes a preloaded tensor-based multiclass classifier through a small JSON API. It is intentionally limited to tabular/vector inputs that are already transformed into the exact numeric feature representation expected by the model.

The tabular adapter does not load model files from a request, fit preprocessing, accept arbitrary Python objects, perform user authentication, or provide a production gateway. Keep model artifact selection and preprocessing in application startup code. Sequence and image inference use separate input contracts; see [Sequence and Image Inference Adapters](sequence-and-image-serving.md).

## Installation

```bash
python -m pip install -e ".[pytorch,serving]"
```

## Application factory

```python
from deep_learning_engineering.models import MLPClassifier
from deep_learning_engineering.serving import load_model_artifact
from deep_learning_engineering.serving.api import create_classification_app

model = MLPClassifier(input_dim=12, num_classes=3)
load_model_artifact(
    "artifacts/classifier.pt",
    model=model,
    expected_architecture="mlp-classifier",
    map_location="cpu",
)
app = create_classification_app(
    model,
    input_dim=12,
    class_names=("class-a", "class-b", "class-c"),
    device="cpu",
)
```

Run it using an ASGI server such as Uvicorn:

```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```

## Endpoints

- GET /health returns readiness plus the model class name, device, input width, and class count.
- POST /v1/predict accepts a JSON object with a non-empty features matrix. Each row must contain exactly input_dim finite numeric values. The response includes class indices, mapped labels, and softmax probabilities.

## Preprocessing

Apply the fitted preprocessor from the training run before calling this API. For example, a tabular classification pipeline can call PreparedTabularClassification.transform_features and then send the resulting numeric feature rows. The API does not automatically apply a scikit-learn object. The deployed model, preprocessor, label mapping, and feature schema must come from the same model artifact/version.

## Operational security

Before exposing the service beyond a trusted local network, add authentication and authorization, TLS termination, rate limits, request-body size limits, concurrency controls, structured request logging, metrics, tracing, and a deployment-specific health/readiness policy. Do not expose debug endpoints or internal artifact paths. Never download or deserialize a model selected by an untrusted request.

The adapter puts the model in evaluation mode and runs inference under torch.inference_mode. It assumes the model is read-only during inference; custom models with mutable state require additional synchronization. Do not use the development TestClient as a production load or performance benchmark.

## Limitations

This endpoint supports one tensor input and multiclass logits. Padded sequences with explicit lengths and RGB image payloads are handled by the separate adapters documented in [Sequence and Image Inference Adapters](sequence-and-image-serving.md). Regression, multilabel, streaming inference, and production gateway controls remain outside these adapters.
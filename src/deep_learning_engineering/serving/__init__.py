"""Model artifact and optional inference-serving contracts."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

from deep_learning_engineering.serving.artifacts import (
    LoadedModelArtifact,
    load_model_artifact,
    save_model_artifact,
)

if TYPE_CHECKING:
    from deep_learning_engineering.serving.api import (
        HealthResponse,
        PredictionRequest,
        PredictionResponse,
        create_classification_app,
    )
    from deep_learning_engineering.serving.image import (
        ImageHealthResponse,
        ImagePredictionRequest,
        create_image_classification_app,
    )
    from deep_learning_engineering.serving.sequence import (
        SequenceHealthResponse,
        SequencePredictionRequest,
        create_sequence_classification_app,
    )


_LAZY_EXPORTS = {
    "HealthResponse": ("deep_learning_engineering.serving.api", "HealthResponse"),
    "ImageHealthResponse": (
        "deep_learning_engineering.serving.image",
        "ImageHealthResponse",
    ),
    "ImagePredictionRequest": (
        "deep_learning_engineering.serving.image",
        "ImagePredictionRequest",
    ),
    "PredictionRequest": ("deep_learning_engineering.serving.api", "PredictionRequest"),
    "PredictionResponse": ("deep_learning_engineering.serving.api", "PredictionResponse"),
    "SequenceHealthResponse": (
        "deep_learning_engineering.serving.sequence",
        "SequenceHealthResponse",
    ),
    "SequencePredictionRequest": (
        "deep_learning_engineering.serving.sequence",
        "SequencePredictionRequest",
    ),
    "create_classification_app": (
        "deep_learning_engineering.serving.api",
        "create_classification_app",
    ),
    "create_image_classification_app": (
        "deep_learning_engineering.serving.image",
        "create_image_classification_app",
    ),
    "create_sequence_classification_app": (
        "deep_learning_engineering.serving.sequence",
        "create_sequence_classification_app",
    ),
}


def __getattr__(name: str) -> Any:
    """Load optional FastAPI adapters only when their public names are requested."""

    try:
        module_name, attribute_name = _LAZY_EXPORTS[name]
    except KeyError as error:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from error

    module = import_module(module_name)
    value = getattr(module, attribute_name)
    globals()[name] = value
    return value


__all__ = [
    "HealthResponse",
    "ImageHealthResponse",
    "ImagePredictionRequest",
    "LoadedModelArtifact",
    "PredictionRequest",
    "PredictionResponse",
    "SequenceHealthResponse",
    "SequencePredictionRequest",
    "create_classification_app",
    "create_image_classification_app",
    "create_sequence_classification_app",
    "load_model_artifact",
    "save_model_artifact",
]

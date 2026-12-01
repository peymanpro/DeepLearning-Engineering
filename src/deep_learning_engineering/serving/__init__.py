"""Model artifact and inference-serving contracts."""

from deep_learning_engineering.serving.artifacts import (
    LoadedModelArtifact,
    load_model_artifact,
    save_model_artifact,
)

__all__ = ["LoadedModelArtifact", "load_model_artifact", "save_model_artifact"]

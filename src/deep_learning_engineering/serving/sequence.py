"""FastAPI inference adapter for padded variable-length sequence classifiers."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StrictInt
from torch import Tensor, nn

from deep_learning_engineering.serving.api import PredictionResponse


class SequencePredictionRequest(BaseModel):
    """JSON payload containing padded sequence rows and optional valid lengths."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    sequences: list[list[list[float]]] = Field(min_length=1)
    lengths: list[StrictInt] | None = None


class SequenceHealthResponse(BaseModel):
    """Non-sensitive runtime and input-contract metadata."""

    status: str
    architecture: str
    device: str
    input_size: int
    num_classes: int
    max_batch_size: int
    max_sequence_length: int


def create_sequence_classification_app(
    model: nn.Module,
    *,
    input_size: int,
    class_names: Sequence[str],
    device: str | torch.device = "cpu",
    max_batch_size: int = 32,
    max_sequence_length: int = 1024,
    max_input_values: int = 2_000_000,
) -> FastAPI:
    """Create an inference API for GRU/LSTM/Transformer-style sequence models.

    Requests carry a dense padded batch and one valid length per sample. When
    lengths are omitted, every timestep is treated as valid. The adapter passes
    `sequences` and `lengths` through the same keyword model-input contract
    used by the training engine.

    This adapter enforces application-level batch and tensor-size limits.
    Configure a request-body limit, authentication, rate limiting, transport
    security, and observability at the ASGI/reverse-proxy deployment boundary.
    """

    if input_size < 1:
        raise ValueError("input_size must be greater than zero")
    if len(class_names) < 2:
        raise ValueError("class_names must contain at least two classes")
    if any(not isinstance(name, str) or not name for name in class_names):
        raise ValueError("class_names must contain non-empty strings")
    if max_batch_size < 1 or max_sequence_length < 1 or max_input_values < 1:
        raise ValueError("sequence serving limits must be positive integers")

    target_device = torch.device(device)
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if target_device.type == "mps":
        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend is None or not mps_backend.is_available():
            raise RuntimeError("MPS was requested but is not available")

    model = model.to(target_device)
    model.eval()
    labels = tuple(class_names)
    application = FastAPI(
        title="Deep Learning Engineering Sequence Inference API",
        version="1.0.0",
        description="Bounded JSON inference for padded variable-length sequence batches.",
    )

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request,
        error: RequestValidationError,
    ) -> JSONResponse:
        """Return validation paths without echoing potentially large input values."""

        del request
        safe_errors = [
            {key: value for key, value in item.items() if key not in {"input", "ctx"}}
            for item in error.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": safe_errors})

    @application.get("/health", response_model=SequenceHealthResponse)
    def health() -> SequenceHealthResponse:
        return SequenceHealthResponse(
            status="ready",
            architecture=model.__class__.__name__,
            device=str(target_device),
            input_size=input_size,
            num_classes=len(labels),
            max_batch_size=max_batch_size,
            max_sequence_length=max_sequence_length,
        )

    @application.post("/v1/predict", response_model=PredictionResponse)
    def predict(request: SequencePredictionRequest) -> PredictionResponse:
        batch_size = len(request.sequences)
        if batch_size > max_batch_size:
            raise HTTPException(
                status_code=413,
                detail=f"batch size must not exceed {max_batch_size}",
            )

        time_steps = len(request.sequences[0])
        if time_steps < 1:
            raise HTTPException(status_code=422, detail="sequences must not be empty")
        if time_steps > max_sequence_length:
            raise HTTPException(
                status_code=413,
                detail=f"sequence length must not exceed {max_sequence_length}",
            )
        if batch_size * time_steps * input_size > max_input_values:
            raise HTTPException(
                status_code=413,
                detail="sequence batch exceeds the configured input-value limit",
            )
        if any(len(sequence) != time_steps for sequence in request.sequences):
            raise HTTPException(
                status_code=422,
                detail="all sequences must share one padded time dimension",
            )
        has_invalid_feature_width = False
        for sequence in request.sequences:
            if any(len(timestep) != input_size for timestep in sequence):
                has_invalid_feature_width = True
                break
        if has_invalid_feature_width:
            raise HTTPException(
                status_code=422,
                detail=f"every timestep must contain exactly {input_size} features",
            )

        valid_lengths = request.lengths
        if valid_lengths is None:
            valid_lengths = [time_steps] * batch_size
        if len(valid_lengths) != batch_size:
            raise HTTPException(
                status_code=422,
                detail="lengths must contain exactly one value per sequence",
            )
        if any(length < 1 or length > time_steps for length in valid_lengths):
            raise HTTPException(
                status_code=422,
                detail=f"every valid length must be between 1 and {time_steps}",
            )

        try:
            sequence_tensor = torch.tensor(
                request.sequences,
                dtype=torch.float32,
                device=target_device,
            )
            lengths_tensor = torch.tensor(
                valid_lengths,
                dtype=torch.int64,
                device=target_device,
            )
        except (TypeError, ValueError, RuntimeError) as error:
            raise HTTPException(status_code=422, detail="sequences must be numeric") from error

        if not bool(torch.isfinite(sequence_tensor).all()):
            raise HTTPException(
                status_code=422,
                detail="sequences must contain only finite values",
            )

        with torch.inference_mode():
            logits = model(sequence_tensor, lengths=lengths_tensor)
            if not isinstance(logits, Tensor):
                raise HTTPException(status_code=500, detail="model did not return a tensor")
            if logits.ndim != 2 or logits.shape != (batch_size, len(labels)):
                raise HTTPException(
                    status_code=500,
                    detail="model output shape does not match the configured class schema",
                )
            if not bool(torch.isfinite(logits).all()):
                raise HTTPException(status_code=500, detail="model produced non-finite logits")
            probabilities = logits.float().softmax(dim=1)
            predicted_indices = probabilities.argmax(dim=1).cpu().tolist()

        return PredictionResponse(
            predicted_indices=[int(index) for index in predicted_indices],
            predicted_labels=[labels[index] for index in predicted_indices],
            probabilities=probabilities.cpu().tolist(),
        )

    return application

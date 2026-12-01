"""Optional FastAPI adapter for tensor-based multiclass inference."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from torch import nn


class PredictionRequest(BaseModel):
    """JSON payload containing already-preprocessed model feature rows."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    features: list[list[float]] = Field(min_length=1)


class PredictionResponse(BaseModel):
    """Batch class predictions and normalized class probabilities."""

    predicted_indices: list[int]
    predicted_labels: list[str]
    probabilities: list[list[float]]


class HealthResponse(BaseModel):
    """Non-sensitive runtime metadata exposed by the health route."""

    status: str
    architecture: str
    device: str
    input_dim: int
    num_classes: int


def create_classification_app(
    model: nn.Module,
    *,
    input_dim: int,
    class_names: Sequence[str],
    device: str | torch.device = "cpu",
) -> FastAPI:
    """Create a JSON API for a ready-to-serve tabular classification model.

    The request accepts features that have already been transformed using the
    exact preprocessing object used during training. This adapter does not
    fit/serialize preprocessors or accept arbitrary Python objects. Add
    authentication, authorization, rate limiting, request-size controls,
    transport security, and observability at the deployment boundary.
    """

    if input_dim < 1:
        raise ValueError("input_dim must be greater than zero")
    if len(class_names) < 2:
        raise ValueError("class_names must contain at least two classes")
    if any(not isinstance(name, str) or not name for name in class_names):
        raise ValueError("class_names must contain non-empty strings")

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
        title="Deep Learning Engineering Inference API",
        version="1.0.0",
        description="Versioned tensor-classification inference endpoint.",
    )

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request,
        error: RequestValidationError,
    ) -> JSONResponse:
        """Return JSON-safe validation details without echoing raw input values."""

        del request
        safe_errors = [
            {key: value for key, value in item.items() if key not in {"input", "ctx"}}
            for item in error.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": safe_errors})

    @application.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            status="ready",
            architecture=model.__class__.__name__,
            device=str(target_device),
            input_dim=input_dim,
            num_classes=len(labels),
        )

    @application.post("/v1/predict", response_model=PredictionResponse)
    def predict(request: PredictionRequest) -> PredictionResponse:
        if not request.features:
            raise HTTPException(status_code=422, detail="features must contain at least one row")
        if any(len(row) != input_dim for row in request.features):
            raise HTTPException(
                status_code=422,
                detail=f"every feature row must contain exactly {input_dim} values",
            )

        try:
            feature_tensor = torch.tensor(
                request.features,
                dtype=torch.float32,
                device=target_device,
            )
        except (TypeError, ValueError, RuntimeError) as error:
            raise HTTPException(status_code=422, detail="features must be numeric") from error
        if not bool(torch.isfinite(feature_tensor).all()):
            raise HTTPException(status_code=422, detail="features must contain only finite values")

        with torch.inference_mode():
            logits = model(feature_tensor)
            if logits.ndim != 2 or logits.shape != (len(request.features), len(labels)):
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

"""FastAPI inference adapter for artifact-bound RGB image classifiers."""

from __future__ import annotations

import base64
import binascii
import warnings
from collections.abc import Mapping, Sequence
from io import BytesIO

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from torch import Tensor, nn

from deep_learning_engineering.data.images import ImageTransformSet
from deep_learning_engineering.serving.api import PredictionResponse


class ImagePredictionRequest(BaseModel):
    """JSON payload containing plain base64-encoded PNG, JPEG, or WebP images."""

    model_config = ConfigDict(extra="forbid")

    images: list[str] = Field(min_length=1)


class ImageHealthResponse(BaseModel):
    """Non-sensitive runtime and preprocessing-contract metadata."""

    status: str
    architecture: str
    device: str
    num_classes: int
    weights_identifier: str | None
    image_preprocessing_sha256: str
    max_batch_size: int
    max_image_bytes: int
    max_image_pixels: int


def create_image_classification_app(
    model: nn.Module,
    *,
    class_names: Sequence[str],
    transforms: ImageTransformSet,
    artifact_metadata: Mapping[str, object],
    device: str | torch.device = "cpu",
    max_batch_size: int = 16,
    max_image_bytes: int = 5 * 1024 * 1024,
    max_image_pixels: int = 16_000_000,
) -> FastAPI:
    """Create a bounded image-inference API bound to a saved preprocessing contract.

    The caller must pass the evaluation transform reconstructed for the
    artifact and the artifact's JSON metadata. The function refuses to start
    when the transform contract or its fingerprint differs from the artifact.
    Requests contain plain base64-encoded PNG, JPEG, or WebP images. Training
    transforms are never used by the endpoint.

    These checks bound decoded image size, pixel count, and batch size. A raw
    HTTP request-body limit, authentication, rate limiting, transport security,
    and observability must still be configured at the ASGI/reverse-proxy boundary.
    """

    if len(class_names) < 2:
        raise ValueError("class_names must contain at least two classes")
    if any(not isinstance(name, str) or not name for name in class_names):
        raise ValueError("class_names must contain non-empty strings")
    if max_batch_size < 1 or max_image_bytes < 1 or max_image_pixels < 1:
        raise ValueError("image serving limits must be positive integers")

    contract = transforms.contract
    expected_contract = contract.to_dict()
    recorded_contract = artifact_metadata.get("image_preprocessing")
    recorded_fingerprint = artifact_metadata.get("image_preprocessing_sha256")
    if recorded_contract != expected_contract:
        raise ValueError("image preprocessing contract does not match the model artifact")
    if recorded_fingerprint != contract.fingerprint:
        raise ValueError("image preprocessing fingerprint does not match the model artifact")

    artifact_weights_identifier = artifact_metadata.get("weights_identifier")
    if artifact_weights_identifier is not None and (
        not isinstance(artifact_weights_identifier, str) or not artifact_weights_identifier
    ):
        raise ValueError("model artifact weights_identifier must be a non-empty string or null")
    expected_weights_identifier = (
        f"ResNet18_Weights.{artifact_weights_identifier}"
        if artifact_weights_identifier is not None
        else None
    )
    if contract.weights_identifier != expected_weights_identifier:
        raise ValueError(
            "image preprocessing weights do not match the model artifact provenance"
        )

    if contract.color_mode != "RGB" or contract.tensor_layout != "CHW":
        raise ValueError("image inference requires an RGB/CHW preprocessing contract")
    if contract.input_range != "normalized":
        raise ValueError("image inference requires normalized model inputs")
    if not callable(transforms.inference):
        raise TypeError("transforms.inference must be callable")

    target_device = torch.device(device)
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if target_device.type == "mps":
        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend is None or not mps_backend.is_available():
            raise RuntimeError("MPS was requested but is not available")

    try:
        from PIL import Image, UnidentifiedImageError
    except ImportError as error:
        raise ImportError(
            "Image inference requires the optional 'vision' extra; "
            "install deep-learning-engineering[vision]."
        ) from error

    model = model.to(target_device)
    model.eval()
    labels = tuple(class_names)
    encoded_size_limit = 4 * ((max_image_bytes + 2) // 3)
    allowed_formats = {"JPEG", "PNG", "WEBP"}
    application = FastAPI(
        title="Deep Learning Engineering Image Inference API",
        version="1.0.0",
        description="RGB image inference with artifact-bound preprocessing.",
    )

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request,
        error: RequestValidationError,
    ) -> JSONResponse:
        """Return validation paths without echoing encoded image content."""

        del request
        safe_errors = [
            {key: value for key, value in item.items() if key not in {"input", "ctx"}}
            for item in error.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": safe_errors})

    @application.get("/health", response_model=ImageHealthResponse)
    def health() -> ImageHealthResponse:
        return ImageHealthResponse(
            status="ready",
            architecture=model.__class__.__name__,
            device=str(target_device),
            num_classes=len(labels),
            weights_identifier=contract.weights_identifier,
            image_preprocessing_sha256=contract.fingerprint,
            max_batch_size=max_batch_size,
            max_image_bytes=max_image_bytes,
            max_image_pixels=max_image_pixels,
        )

    def decode_and_transform(encoded_image: str) -> Tensor:
        if not encoded_image:
            raise HTTPException(status_code=422, detail="image payload must not be empty")
        if len(encoded_image) > encoded_size_limit:
            raise HTTPException(status_code=413, detail="encoded image exceeds the size limit")
        try:
            image_bytes = base64.b64decode(encoded_image, validate=True)
        except (binascii.Error, ValueError) as error:
            raise HTTPException(status_code=422, detail="image must be valid base64") from error
        if not image_bytes:
            raise HTTPException(status_code=422, detail="decoded image must not be empty")
        if len(image_bytes) > max_image_bytes:
            raise HTTPException(status_code=413, detail="decoded image exceeds the size limit")

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(BytesIO(image_bytes)) as source:
                    if source.format not in allowed_formats:
                        raise HTTPException(
                            status_code=415,
                            detail="only PNG, JPEG, and WebP images are supported",
                        )
                    width, height = source.size
                    if width < 1 or height < 1:
                        raise HTTPException(status_code=422, detail="image dimensions are invalid")
                    if width * height > max_image_pixels:
                        raise HTTPException(
                            status_code=413,
                            detail="image pixel count exceeds the configured limit",
                        )
                    if getattr(source, "n_frames", 1) != 1:
                        raise HTTPException(
                            status_code=415,
                            detail="animated images are not supported",
                        )
                    source.load()
                    rgb_image = source.convert("RGB")
        except HTTPException:
            raise
        except (
            Image.DecompressionBombError,
            Image.DecompressionBombWarning,
            OSError,
            UnidentifiedImageError,
            ValueError,
        ) as error:
            raise HTTPException(
                status_code=422,
                detail="image data is invalid or unreadable",
            ) from error

        try:
            transformed = transforms.inference(rgb_image)
        except (OSError, TypeError, ValueError) as error:
            raise HTTPException(status_code=422, detail="image preprocessing failed") from error
        if not isinstance(transformed, Tensor):
            raise HTTPException(status_code=500, detail="image transform did not return a tensor")
        if transformed.ndim != 3 or transformed.shape[0] != 3:
            raise HTTPException(
                status_code=500,
                detail="image transform must return a tensor with shape (3, height, width)",
            )
        if not transformed.is_floating_point() or transformed.device.type != "cpu":
            raise HTTPException(
                status_code=500,
                detail="image transform must return a floating-point CPU tensor",
            )
        if transformed.shape[1] < 1 or transformed.shape[2] < 1:
            raise HTTPException(status_code=500, detail="image transform returned empty dimensions")
        if not bool(torch.isfinite(transformed).all()):
            raise HTTPException(
                status_code=500,
                detail="image transform returned non-finite tensor values",
            )
        return transformed.contiguous()

    @application.post("/v1/predict", response_model=PredictionResponse)
    def predict(request: ImagePredictionRequest) -> PredictionResponse:
        if len(request.images) > max_batch_size:
            raise HTTPException(
                status_code=413,
                detail=f"image batch size must not exceed {max_batch_size}",
            )

        tensors = [decode_and_transform(encoded) for encoded in request.images]
        reference_shape = tensors[0].shape
        if any(tensor.shape != reference_shape for tensor in tensors[1:]):
            raise HTTPException(
                status_code=422,
                detail="all preprocessed images in a batch must share the same tensor shape",
            )
        image_batch = torch.stack(tensors).to(target_device)

        with torch.inference_mode():
            logits = model(image_batch)
            if not isinstance(logits, Tensor):
                raise HTTPException(status_code=500, detail="model did not return a tensor")
            if logits.ndim != 2 or logits.shape != (len(tensors), len(labels)):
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

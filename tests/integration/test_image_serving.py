"""Integration tests for artifact-bound RGB image inference serving."""

from __future__ import annotations

import base64
from io import BytesIO

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("fastapi")
pytest.importorskip("httpx")
PIL = pytest.importorskip("PIL")

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from deep_learning_engineering.data.images import build_resnet18_image_transforms  # noqa: E402
from deep_learning_engineering.models import ResNet18Classifier  # noqa: E402
from deep_learning_engineering.serving import create_image_classification_app  # noqa: E402


def encode_rgb_image(size: tuple[int, int] = (32, 32)) -> str:
    image = Image.new("RGB", size, (48, 96, 144))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def make_app(*, max_image_pixels: int = 4096):
    transforms = build_resnet18_image_transforms(
        weights=None,
        image_size=32,
        augment=False,
    )
    model = ResNet18Classifier(num_classes=2, pretrained=False)
    metadata = {
        "image_preprocessing": transforms.contract.to_dict(),
        "image_preprocessing_sha256": transforms.contract.fingerprint,
        "weights_identifier": transforms.contract.weights_identifier,
    }
    app = create_image_classification_app(
        model,
        class_names=("negative", "positive"),
        transforms=transforms,
        artifact_metadata=metadata,
        device="cpu",
        max_batch_size=2,
        max_image_bytes=1024 * 1024,
        max_image_pixels=max_image_pixels,
    )
    return app, transforms, metadata


def test_image_endpoint_uses_artifact_bound_preprocessing_and_predicts() -> None:
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        app, _, _ = make_app()
        response = TestClient(app).post(
            "/v1/predict",
            json={"images": [encode_rgb_image(), encode_rgb_image((24, 28))]},
        )

        assert response.status_code == 200
        payload = response.json()
        assert len(payload["predicted_indices"]) == 2
        assert len(payload["predicted_labels"]) == 2
        assert all(len(row) == 2 for row in payload["probabilities"])
        assert all(sum(row) == pytest.approx(1.0) for row in payload["probabilities"])
    finally:
        torch.set_num_threads(previous_threads)


def test_image_endpoint_rejects_invalid_base64_and_oversized_images() -> None:
    client = TestClient(make_app(max_image_pixels=256)[0])
    invalid = client.post("/v1/predict", json={"images": ["not-base64"]})
    oversized = client.post("/v1/predict", json={"images": [encode_rgb_image((32, 32))]})

    assert invalid.status_code == 422
    assert oversized.status_code == 413


def test_image_endpoint_rejects_artifact_preprocessing_mismatch() -> None:
    app, transforms, metadata = make_app()
    mismatched_metadata = dict(metadata)
    mismatched_metadata["image_preprocessing_sha256"] = "0" * 64

    with pytest.raises(ValueError, match="fingerprint does not match"):
        create_image_classification_app(
            ResNet18Classifier(num_classes=2, pretrained=False),
            class_names=("negative", "positive"),
            transforms=transforms,
            artifact_metadata=mismatched_metadata,
        )


def test_image_health_exposes_the_verified_preprocessing_fingerprint() -> None:
    app, transforms, _ = make_app()
    response = TestClient(app).get("/health")

    assert response.status_code == 200
    assert response.json()["num_classes"] == 2
    assert response.json()["image_preprocessing_sha256"] == transforms.contract.fingerprint


def test_image_serving_uses_artifact_weight_provenance_for_offline_model() -> None:
    transforms = build_resnet18_image_transforms(weights="DEFAULT", augment=False)
    model = ResNet18Classifier(num_classes=2, pretrained=False)
    assert model.weights_identifier is None

    metadata = {
        "image_preprocessing": transforms.contract.to_dict(),
        "image_preprocessing_sha256": transforms.contract.fingerprint,
        "weights_identifier": transforms.contract.weights_identifier.removeprefix(
            "ResNet18_Weights."
        ),
    }
    app = create_image_classification_app(
        model,
        class_names=("negative", "positive"),
        transforms=transforms,
        artifact_metadata=metadata,
        device="cpu",
    )

    response = TestClient(app).get("/health")
    assert response.status_code == 200
    assert response.json()["weights_identifier"] == transforms.contract.weights_identifier

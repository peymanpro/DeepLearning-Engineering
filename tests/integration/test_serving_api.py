"""Tests for the optional FastAPI classification inference adapter."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from deep_learning_engineering.serving.api import create_classification_app  # noqa: E402


def make_model() -> torch.nn.Linear:
    model = torch.nn.Linear(2, 2)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[2.0, 0.0], [0.0, 2.0]]))
        model.bias.zero_()
    return model


def test_classification_api_health_and_batch_predictions() -> None:
    app = create_classification_app(
        make_model(),
        input_dim=2,
        class_names=("left", "right"),
    )
    client = TestClient(app)

    health = client.get("/health")
    response = client.post(
        "/v1/predict",
        json={"features": [[2.0, 0.0], [0.0, 3.0]]},
    )

    assert health.status_code == 200
    assert health.json()["status"] == "ready"
    assert response.status_code == 200
    body = response.json()
    assert body["predicted_indices"] == [0, 1]
    assert body["predicted_labels"] == ["left", "right"]
    assert len(body["probabilities"]) == 2
    assert sum(body["probabilities"][0]) == pytest.approx(1.0)


def test_classification_api_rejects_wrong_feature_width_and_non_finite_data() -> None:
    client = TestClient(
        create_classification_app(
            make_model(),
            input_dim=2,
            class_names=("left", "right"),
        )
    )
    wrong_width = client.post("/v1/predict", json={"features": [[1.0, 2.0, 3.0]]})
    non_finite = client.post(
        "/v1/predict",
        content='{"features": [[NaN, 1.0]]}',
        headers={"content-type": "application/json"},
    )

    assert wrong_width.status_code == 422
    assert non_finite.status_code == 422


def test_classification_api_rejects_invalid_model_configuration() -> None:
    with pytest.raises(ValueError, match="input_dim"):
        create_classification_app(make_model(), input_dim=0, class_names=("a", "b"))
    with pytest.raises(ValueError, match="class_names"):
        create_classification_app(make_model(), input_dim=2, class_names=("only-one",))

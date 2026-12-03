"""Integration tests for variable-length sequence inference serving."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from deep_learning_engineering.models import RecurrentSequenceClassifier  # noqa: E402
from deep_learning_engineering.serving import create_sequence_classification_app  # noqa: E402


def make_app(*, max_batch_size: int = 4):
    model = RecurrentSequenceClassifier(
        input_size=2,
        hidden_size=4,
        num_classes=3,
        cell="gru",
        bidirectional=True,
    )
    return create_sequence_classification_app(
        model,
        input_size=2,
        class_names=("alpha", "beta", "gamma"),
        device="cpu",
        max_batch_size=max_batch_size,
        max_sequence_length=8,
        max_input_values=256,
    )


def test_sequence_endpoint_preserves_valid_lengths_and_returns_probabilities() -> None:
    client = TestClient(make_app())
    response = client.post(
        "/v1/predict",
        json={
            "sequences": [
                [[0.1, 0.2], [0.2, 0.3], [0.0, 0.0], [0.0, 0.0]],
                [[0.4, 0.1], [0.2, 0.5], [0.3, 0.2], [0.0, 0.0]],
            ],
            "lengths": [2, 3],
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert len(payload["predicted_indices"]) == 2
    assert len(payload["predicted_labels"]) == 2
    assert len(payload["probabilities"]) == 2
    assert all(len(row) == 3 for row in payload["probabilities"])
    assert all(sum(row) == pytest.approx(1.0) for row in payload["probabilities"])


def test_sequence_endpoint_defaults_lengths_to_full_sequence() -> None:
    client = TestClient(make_app())
    response = client.post(
        "/v1/predict",
        json={"sequences": [[[0.1, 0.2], [0.3, 0.4]]]},
    )

    assert response.status_code == 200
    assert len(response.json()["predicted_indices"]) == 1


@pytest.mark.parametrize(
    "payload",
    [
        {"sequences": [[[0.1, 0.2], [0.3, 0.4]]], "lengths": [0]},
        {"sequences": [[[0.1, 0.2], [0.3, 0.4]]], "lengths": [3]},
        {
            "sequences": [[[0.1, 0.2], [0.3, 0.4]]],
            "lengths": [1, 2],
        },
        {"sequences": [[[0.1], [0.3]]]},
        {"sequences": [[[0.1, 0.2], [0.3, 0.4]], [[0.2, 0.3]]]},
    ],
)
def test_sequence_endpoint_rejects_invalid_shapes_and_lengths(payload) -> None:
    response = TestClient(make_app()).post("/v1/predict", json=payload)

    assert response.status_code == 422


def test_sequence_endpoint_enforces_batch_and_sequence_limits() -> None:
    client = TestClient(make_app(max_batch_size=1))
    too_many = client.post(
        "/v1/predict",
        json={
            "sequences": [
                [[0.1, 0.2]],
                [[0.2, 0.3]],
            ]
        },
    )
    too_long = client.post(
        "/v1/predict",
        json={"sequences": [[[0.1, 0.2]] * 9]},
    )

    assert too_many.status_code == 413
    assert too_long.status_code == 413


def test_sequence_health_exposes_the_declared_input_contract() -> None:
    response = TestClient(make_app()).get("/health")

    assert response.status_code == 200
    assert response.json()["input_size"] == 2
    assert response.json()["num_classes"] == 3
    assert response.json()["max_sequence_length"] == 8

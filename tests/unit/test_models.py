"""Tests for reusable model components."""

import pytest

torch = pytest.importorskip("torch")

from deep_learning_engineering.models import MLPClassifier  # noqa: E402


def test_mlp_classifier_returns_logits_with_expected_shape() -> None:
    model = MLPClassifier(input_dim=5, num_classes=3, hidden_dims=(16, 8), dropout=0.1)
    logits = model(torch.randn(4, 5))

    assert logits.shape == (4, 3)


def test_mlp_classifier_rejects_incorrect_feature_dimension() -> None:
    model = MLPClassifier(input_dim=5, num_classes=2)
    with pytest.raises(ValueError, match="expected 5 input features"):
        model(torch.randn(3, 4))


def test_mlp_classifier_validates_configuration() -> None:
    with pytest.raises(ValueError, match="num_classes"):
        MLPClassifier(input_dim=4, num_classes=1)

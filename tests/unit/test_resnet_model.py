"""Tests for the optional TorchVision ResNet-18 model adapter."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from deep_learning_engineering.models import ResNet18Classifier  # noqa: E402


def test_resnet18_classifier_returns_logits() -> None:
    model = ResNet18Classifier(num_classes=5, pretrained=False, freeze_backbone=True)
    model.eval()
    with torch.inference_mode():
        logits = model(torch.randn(2, 3, 64, 64))

    assert logits.shape == (2, 5)
    assert all(not parameter.requires_grad for parameter in model.backbone.conv1.parameters())
    assert all(parameter.requires_grad for parameter in model.backbone.fc.parameters())


def test_resnet18_classifier_rejects_invalid_input() -> None:
    model = ResNet18Classifier(num_classes=2)
    with pytest.raises(ValueError, match="three-channel"):
        model(torch.randn(2, 1, 64, 64))
    with pytest.raises(ValueError, match="at least 32"):
        model(torch.randn(2, 3, 16, 16))
    with pytest.raises(ValueError, match="shape"):
        model(torch.randn(2, 64, 64))


def test_frozen_resnet_does_not_update_batchnorm_running_statistics() -> None:
    model = ResNet18Classifier(num_classes=3, pretrained=False, freeze_backbone=True)
    model.train()
    running_mean = model.backbone.bn1.running_mean.detach().clone()

    model(torch.randn(4, 3, 64, 64))

    assert not model.backbone.bn1.training
    assert model.backbone.fc.training
    assert torch.equal(model.backbone.bn1.running_mean, running_mean)

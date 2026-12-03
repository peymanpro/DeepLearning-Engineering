"""ResNet-18 image classification using TorchVision model weights."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class ResNet18Classifier(nn.Module):
    """TorchVision ResNet-18 classifier with optional ImageNet initialization.

    TorchVision is imported only when the model is constructed so other
    PyTorch-based model modules do not require the optional vision extra.
    When pretrained=True, the official ResNet-18 ImageNet weights are loaded
    and the final classification layer is replaced for the requested classes.
    """

    def __init__(
        self,
        *,
        num_classes: int,
        pretrained: bool = False,
        freeze_backbone: bool = False,
    ) -> None:
        super().__init__()
        if num_classes < 2:
            raise ValueError("num_classes must be at least two")

        try:
            from torchvision.models import ResNet18_Weights, resnet18
        except ImportError as error:
            raise ImportError(
                "ResNet18Classifier requires the optional 'vision' extra; "
                "install it with pip install deep-learning-engineering[vision] "
                "or install a platform-matched TorchVision wheel."
            ) from error

        weights = ResNet18_Weights.DEFAULT if pretrained else None
        backbone = resnet18(weights=weights)
        feature_count = backbone.fc.in_features
        backbone.fc = nn.Linear(feature_count, num_classes)

        if freeze_backbone:
            for parameter in backbone.parameters():
                parameter.requires_grad_(False)
            for parameter in backbone.fc.parameters():
                parameter.requires_grad_(True)

        self.num_classes = num_classes
        self.freeze_backbone = freeze_backbone
        self.weights_identifier = weights.name if weights is not None else None
        self.backbone = backbone

    def train(self, mode: bool = True) -> ResNet18Classifier:
        """Keep frozen backbone BatchNorm statistics fixed during head training."""

        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
            self.backbone.fc.train(mode)
        return self

    def forward(self, images: Tensor) -> Tensor:
        """Return unnormalized class logits from NCHW image batches."""

        if images.ndim != 4:
            raise ValueError("images must have shape (batch, channels, height, width)")
        if images.shape[0] < 1:
            raise ValueError("image batch must not be empty")
        if images.shape[1] != 3:
            raise ValueError("ResNet18Classifier expects three-channel RGB images")
        if images.shape[2] < 32 or images.shape[3] < 32:
            raise ValueError("image height and width must be at least 32 pixels")
        if not images.is_floating_point():
            raise TypeError("images must use a floating-point dtype")
        if not bool(torch.isfinite(images).all()):
            raise ValueError("images must contain only finite values")
        return torch.as_tensor(self.backbone(images))

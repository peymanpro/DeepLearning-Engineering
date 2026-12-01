"""Configurable multilayer perceptron classifier built with PyTorch."""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

from torch import Tensor, nn


class MLPClassifier(nn.Module):
    """A compact feed-forward classifier that returns unnormalized class logits."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dims: Sequence[int] = (128, 64),
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if input_dim < 1:
            raise ValueError("input_dim must be greater than zero")
        if num_classes < 2:
            raise ValueError("num_classes must be at least two")
        if any(width < 1 for width in hidden_dims):
            raise ValueError("hidden layer widths must be greater than zero")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1)")

        layers: list[nn.Module] = []
        current_dim = input_dim
        for width in hidden_dims:
            layers.extend((nn.Linear(current_dim, width), nn.GELU()))
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            current_dim = width
        layers.append(nn.Linear(current_dim, num_classes))

        self.input_dim = input_dim
        self.num_classes = num_classes
        self.network = nn.Sequential(*layers)

    def forward(self, features: Tensor) -> Tensor:
        if features.ndim != 2:
            raise ValueError("MLPClassifier expects a 2D batch with shape (batch, features)")
        if features.shape[1] != self.input_dim:
            raise ValueError(f"expected {self.input_dim} input features, got {features.shape[1]}")
        return cast(Tensor, self.network(features))

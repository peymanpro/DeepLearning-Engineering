"""Transformer-encoder sequence classification using native PyTorch attention."""

from __future__ import annotations

from typing import cast

import torch
from torch import Tensor, nn


class TransformerSequenceClassifier(nn.Module):
    """Bidirectional Transformer encoder for fixed or padded sequence batches.

    Inputs use batch-first layout: (batch, time, features). An optional
    lengths vector creates a padding mask so valid tokens never attend to
    padded key positions. The final sequence representation is masked mean
    pooling over valid output positions.
    """

    def __init__(
        self,
        *,
        input_size: int,
        model_dim: int,
        num_heads: int,
        num_layers: int,
        num_classes: int,
        feedforward_dim: int | None = None,
        max_sequence_length: int = 1024,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if input_size < 1:
            raise ValueError("input_size must be greater than zero")
        if num_heads < 1:
            raise ValueError("num_heads must be greater than zero")
        if model_dim < 1 or model_dim % num_heads != 0:
            raise ValueError("model_dim must be positive and divisible by num_heads")
        if num_layers < 1:
            raise ValueError("num_layers must be greater than zero")
        if num_classes < 2:
            raise ValueError("num_classes must be at least two")
        if max_sequence_length < 1:
            raise ValueError("max_sequence_length must be greater than zero")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1)")

        hidden_dim = feedforward_dim if feedforward_dim is not None else model_dim * 4
        if hidden_dim < 1:
            raise ValueError("feedforward_dim must be greater than zero")

        self.input_size = input_size
        self.model_dim = model_dim
        self.max_sequence_length = max_sequence_length
        self.input_projection = nn.Linear(input_size, model_dim)
        self.position_embedding = nn.Embedding(max_sequence_length, model_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )
        self.norm = nn.LayerNorm(model_dim)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(model_dim, num_classes)

    def forward(self, sequences: Tensor, lengths: Tensor | None = None) -> Tensor:
        """Return class logits for the sequence batch."""

        if sequences.ndim != 3:
            raise ValueError("sequences must have shape (batch, time, features)")
        batch_size, time_steps, feature_count = sequences.shape
        if batch_size < 1 or time_steps < 1:
            raise ValueError("sequence batch and time dimensions must be non-empty")
        if feature_count != self.input_size:
            raise ValueError(
                f"expected {self.input_size} input features, got {feature_count}"
            )
        if time_steps > self.max_sequence_length:
            raise ValueError(
                f"sequence length {time_steps} exceeds max_sequence_length "
                f"{self.max_sequence_length}"
            )
        if not sequences.is_floating_point():
            raise TypeError("sequences must use a floating-point dtype")
        if not bool(torch.isfinite(sequences).all()):
            raise ValueError("sequences must contain only finite values")

        padding_mask: Tensor | None = None
        if lengths is not None:
            if lengths.ndim != 1 or lengths.shape[0] != batch_size:
                raise ValueError("lengths must have shape (batch,)")
            if lengths.dtype not in (torch.int32, torch.int64):
                raise TypeError("lengths must use an integer dtype")
            if bool(((lengths < 1) | (lengths > time_steps)).any()):
                raise ValueError("each sequence length must be between 1 and the padded time size")
            positions = torch.arange(time_steps, device=sequences.device).unsqueeze(0)
            padding_mask = positions >= lengths.to(device=sequences.device).unsqueeze(1)

        positions = torch.arange(time_steps, device=sequences.device).unsqueeze(0)
        embedded = self.input_projection(sequences) + self.position_embedding(positions)
        encoded = self.encoder(embedded, src_key_padding_mask=padding_mask)
        encoded = self.norm(encoded)

        if padding_mask is None:
            pooled = encoded.mean(dim=1)
        else:
            valid_tokens = (~padding_mask).unsqueeze(-1)
            pooled = (encoded * valid_tokens).sum(dim=1) / lengths.to(
                device=encoded.device,
                dtype=encoded.dtype,
            ).unsqueeze(1)
        return cast(Tensor, self.classifier(self.dropout(pooled)))

"""Variable-length sequence classification using native PyTorch recurrent layers."""

from __future__ import annotations

from typing import Literal, cast

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pack_padded_sequence

RecurrentCell = Literal["gru", "lstm"]


class RecurrentSequenceClassifier(nn.Module):
    """GRU/LSTM sequence classifier with optional variable-length packing.

    Input tensors use batch-first layout: (batch, time, features). Lengths may
    be provided for padded batches; in that case, padded timesteps are excluded
    from the recurrent computation and the final hidden state is used.
    """

    def __init__(
        self,
        *,
        input_size: int,
        hidden_size: int,
        num_classes: int,
        cell: RecurrentCell = "gru",
        num_layers: int = 1,
        bidirectional: bool = False,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if input_size < 1:
            raise ValueError("input_size must be greater than zero")
        if hidden_size < 1:
            raise ValueError("hidden_size must be greater than zero")
        if num_classes < 2:
            raise ValueError("num_classes must be at least two")
        if num_layers < 1:
            raise ValueError("num_layers must be at least one")
        if cell not in ("gru", "lstm"):
            raise ValueError("cell must be either 'gru' or 'lstm'")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1)")

        recurrent_type = nn.GRU if cell == "gru" else nn.LSTM
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        self.num_layers = num_layers
        self.num_directions = 2 if bidirectional else 1
        self.cell = cell
        self.recurrent = recurrent_type(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        output_size = hidden_size * self.num_directions
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(output_size, num_classes)

    def forward(self, sequences: Tensor, lengths: Tensor | None = None) -> Tensor:
        """Return class logits for a padded or unpadded sequence batch."""

        if sequences.ndim != 3:
            raise ValueError("sequences must have shape (batch, time, features)")
        if sequences.shape[0] < 1 or sequences.shape[1] < 1:
            raise ValueError("sequence batch and time dimensions must be non-empty")
        if sequences.shape[2] != self.input_size:
            raise ValueError(
                f"expected {self.input_size} input features, got {sequences.shape[2]}"
            )
        if not sequences.is_floating_point():
            raise TypeError("sequences must use a floating-point dtype")
        if not bool(torch.isfinite(sequences).all()):
            raise ValueError("sequences must contain only finite values")

        if lengths is None:
            _, hidden = self.recurrent(sequences)
        else:
            if lengths.ndim != 1 or lengths.shape[0] != sequences.shape[0]:
                raise ValueError("lengths must have shape (batch,)")
            if lengths.dtype not in (torch.int32, torch.int64):
                raise TypeError("lengths must use an integer dtype")
            if bool(((lengths < 1) | (lengths > sequences.shape[1])).any()):
                raise ValueError("each sequence length must be between 1 and the padded time size")
            packed = pack_padded_sequence(
                sequences,
                lengths.detach().to(device="cpu", dtype=torch.int64),
                batch_first=True,
                enforce_sorted=False,
            )
            _, hidden = self.recurrent(packed)

        hidden_state = hidden[0] if self.cell == "lstm" else hidden
        final_layer = hidden_state.view(
            self.num_layers,
            self.num_directions,
            sequences.shape[0],
            self.hidden_size,
        )[-1]
        pooled = final_layer.transpose(0, 1).reshape(
            sequences.shape[0],
            self.hidden_size * self.num_directions,
        )
        return cast(Tensor, self.classifier(self.dropout(pooled)))

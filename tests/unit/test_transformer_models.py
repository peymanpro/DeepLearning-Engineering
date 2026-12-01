"""Tests for Transformer attention, padding masks, and input contracts."""

import pytest

torch = pytest.importorskip("torch")

from deep_learning_engineering.models import TransformerSequenceClassifier  # noqa: E402


def make_model() -> TransformerSequenceClassifier:
    torch.manual_seed(101)
    return TransformerSequenceClassifier(
        input_size=4,
        model_dim=16,
        num_heads=4,
        num_layers=2,
        num_classes=3,
        dropout=0.0,
        max_sequence_length=20,
    )


def test_transformer_sequence_classifier_returns_logits() -> None:
    model = make_model()
    logits = model(torch.randn(5, 9, 4))

    assert logits.shape == (5, 3)
    assert torch.isfinite(logits).all()


def test_transformer_padding_mask_excludes_padded_values() -> None:
    model = make_model()
    sequences = torch.randn(3, 10, 4)
    lengths = torch.tensor([10, 7, 4], dtype=torch.long)
    altered = sequences.clone()
    for row, length in enumerate(lengths.tolist()):
        altered[row, length:] = -10000.0

    original_logits = model(sequences, lengths)
    altered_logits = model(altered, lengths)

    assert torch.allclose(original_logits, altered_logits, atol=1e-5)


def test_transformer_validates_dimensions_and_lengths() -> None:
    model = make_model()
    with pytest.raises(ValueError, match="model_dim"):
        TransformerSequenceClassifier(
            input_size=4,
            model_dim=15,
            num_heads=4,
            num_layers=1,
            num_classes=2,
        )
    with pytest.raises(ValueError, match="exceeds max_sequence_length"):
        model(torch.randn(2, 21, 4))
    with pytest.raises(ValueError, match="between 1"):
        model(torch.randn(2, 4, 4), torch.tensor([4, 0]))


def test_transformer_rejects_non_finite_inputs() -> None:
    model = make_model()
    sequences = torch.randn(2, 5, 4)
    sequences[0, 0, 0] = float("inf")

    with pytest.raises(ValueError, match="finite"):
        model(sequences)

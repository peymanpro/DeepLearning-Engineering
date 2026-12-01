"""Tests for GRU and LSTM sequence classification."""

import pytest

torch = pytest.importorskip("torch")

from deep_learning_engineering.models import RecurrentSequenceClassifier  # noqa: E402


@pytest.mark.parametrize("cell", ["gru", "lstm"])
@pytest.mark.parametrize("bidirectional", [False, True])
def test_recurrent_classifier_returns_batch_class_logits(
    cell: str,
    bidirectional: bool,
) -> None:
    model = RecurrentSequenceClassifier(
        input_size=5,
        hidden_size=12,
        num_classes=4,
        cell=cell,
        num_layers=2,
        bidirectional=bidirectional,
        dropout=0.1,
    )
    logits = model(torch.randn(6, 9, 5))

    assert logits.shape == (6, 4)
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize("cell", ["gru", "lstm"])
def test_packed_sequence_output_ignores_padded_suffix(cell: str) -> None:
    torch.manual_seed(101)
    model = RecurrentSequenceClassifier(
        input_size=3,
        hidden_size=7,
        num_classes=2,
        cell=cell,
        bidirectional=True,
    )
    sequences = torch.randn(4, 8, 3)
    lengths = torch.tensor([8, 6, 4, 2], dtype=torch.long)
    altered = sequences.clone()
    for row, length in enumerate(lengths.tolist()):
        altered[row, length:] = 10_000.0

    original_logits = model(sequences, lengths)
    altered_logits = model(altered, lengths)

    assert torch.allclose(original_logits, altered_logits, atol=1e-6)


def test_recurrent_classifier_rejects_invalid_sequence_shapes_and_lengths() -> None:
    model = RecurrentSequenceClassifier(input_size=3, hidden_size=5, num_classes=2)
    with pytest.raises(ValueError, match="shape"):
        model(torch.randn(2, 3))
    with pytest.raises(ValueError, match="between 1"):
        model(torch.randn(2, 5, 3), torch.tensor([5, 0]))
    with pytest.raises(TypeError, match="integer dtype"):
        model(torch.randn(2, 5, 3), torch.tensor([5.0, 2.0]))


def test_recurrent_classifier_rejects_non_finite_inputs() -> None:
    model = RecurrentSequenceClassifier(input_size=2, hidden_size=4, num_classes=3)
    sequences = torch.randn(2, 5, 2)
    sequences[0, 0, 0] = float("nan")

    with pytest.raises(ValueError, match="finite"):
        model(sequences)

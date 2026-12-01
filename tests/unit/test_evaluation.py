"""Tests for TorchMetrics-backed multiclass classification diagnostics."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchmetrics")

from deep_learning_engineering.evaluation import evaluate_multiclass_logits  # noqa: E402


def test_multiclass_report_returns_macro_metrics_and_confusion_matrix() -> None:
    logits = torch.tensor(
        [
            [5.0, 0.1, 0.0],
            [0.2, 4.0, 0.1],
            [0.1, 0.2, 3.0],
            [0.1, 0.2, 3.0],
        ]
    )
    targets = torch.tensor([0, 1, 2, 1], dtype=torch.long)

    report = evaluate_multiclass_logits(logits, targets, num_classes=3)

    assert report.samples == 4
    assert report.accuracy == pytest.approx(0.75)
    assert report.confusion_matrix.shape == (3, 3)
    assert report.confusion_matrix.tolist() == [[1, 0, 0], [0, 1, 1], [0, 0, 1]]
    assert report.precision_per_class == pytest.approx((1.0, 1.0, 0.5))
    assert report.recall_per_class == pytest.approx((1.0, 0.5, 1.0))
    assert report.f1_per_class == pytest.approx((1.0, 2.0 / 3.0, 2.0 / 3.0))
    assert report.support_per_class == (1, 2, 1)
    assert report.macro_precision == pytest.approx(5.0 / 6.0)
    assert report.macro_recall == pytest.approx(5.0 / 6.0)
    assert report.macro_f1 == pytest.approx(7.0 / 9.0)
    assert 0.0 <= report.expected_calibration_error <= 1.0


def test_report_uses_explicit_softmax_for_logits_in_zero_one_range() -> None:
    logits = torch.tensor([[0.8, 0.2], [0.2, 0.8]], dtype=torch.float32)
    targets = torch.tensor([0, 1], dtype=torch.long)

    report = evaluate_multiclass_logits(logits, targets, num_classes=2)

    assert report.accuracy == 1.0
    assert report.macro_precision == 1.0
    assert report.macro_recall == 1.0
    assert report.macro_f1 == 1.0


@pytest.mark.parametrize(
    ("logits", "targets", "num_classes", "message"),
    [
        (torch.empty(0, 2), torch.empty(0, dtype=torch.long), 2, "at least one"),
        (torch.ones(2, 3), torch.tensor([0, 1]), 2, "num_classes"),
        (torch.ones(2, 2), torch.tensor([[0], [1]]), 2, "targets must have shape"),
        (torch.ones(2, 2), torch.tensor([0, 2]), 2, "range"),
        (torch.tensor([[float("nan"), 0.0]]), torch.tensor([0]), 2, "finite"),
    ],
)
def test_report_rejects_invalid_inputs(
    logits: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
    message: str,
) -> None:
    with pytest.raises((ValueError, TypeError), match=message):
        evaluate_multiclass_logits(logits, targets, num_classes=num_classes)


def test_report_rejects_invalid_calibration_bin_count() -> None:
    with pytest.raises(ValueError, match="calibration_bins"):
        evaluate_multiclass_logits(
            torch.ones(2, 2),
            torch.tensor([0, 1]),
            num_classes=2,
            calibration_bins=0,
        )

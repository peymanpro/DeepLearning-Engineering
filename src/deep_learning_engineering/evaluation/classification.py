"""Multiclass classification diagnostics powered by TorchMetrics."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor
from torchmetrics.functional.classification import (
    multiclass_accuracy,
    multiclass_calibration_error,
    multiclass_confusion_matrix,
    multiclass_f1_score,
    multiclass_precision,
    multiclass_recall,
)


@dataclass(frozen=True, slots=True)
class ClassificationReport:
    """Immutable aggregate and per-class classification diagnostics."""

    samples: int
    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    expected_calibration_error: float
    confusion_matrix: Tensor
    precision_per_class: tuple[float, ...]
    recall_per_class: tuple[float, ...]
    f1_per_class: tuple[float, ...]
    support_per_class: tuple[int, ...]


def evaluate_multiclass_logits(
    logits: Tensor,
    targets: Tensor,
    *,
    num_classes: int,
    calibration_bins: int = 15,
) -> ClassificationReport:
    """Compute accuracy, macro metrics, confusion matrix, and top-label ECE.

    Inputs are raw, unnormalized logits with shape (samples, classes) and
    int64 targets with shape (samples,). Softmax is applied explicitly before
    metrics that accept probabilities, avoiding TorchMetrics' input heuristic
    for logits whose values happen to lie inside [0, 1].

    Metric functions are provided by TorchMetrics rather than reimplemented
    locally. The returned confusion matrix is moved to CPU for easy reporting.
    """

    if num_classes < 2:
        raise ValueError("num_classes must be at least two")
    if calibration_bins < 1:
        raise ValueError("calibration_bins must be greater than zero")
    if logits.ndim != 2 or logits.shape[1] != num_classes:
        raise ValueError("logits must have shape (samples, num_classes)")
    if targets.ndim != 1 or targets.shape[0] != logits.shape[0]:
        raise ValueError("targets must have shape (samples,) and match the logits batch")
    if logits.shape[0] == 0:
        raise ValueError("at least one prediction is required")
    if not logits.is_floating_point():
        raise TypeError("logits must use a floating-point dtype")
    if targets.dtype != torch.long:
        raise TypeError("targets must use torch.int64 (torch.long)")
    if not bool(torch.isfinite(logits).all()):
        raise ValueError("logits must contain only finite values")
    if bool(((targets < 0) | (targets >= num_classes)).any()):
        raise ValueError("targets must be in the range [0, num_classes)")

    probabilities = logits.detach().float().softmax(dim=1)
    target_values = targets.detach()
    accuracy = multiclass_accuracy(
        probabilities,
        target_values,
        num_classes=num_classes,
        average="micro",
    )
    macro_precision = multiclass_precision(
        probabilities,
        target_values,
        num_classes=num_classes,
        average="macro",
        zero_division=0,
    )
    macro_recall = multiclass_recall(
        probabilities,
        target_values,
        num_classes=num_classes,
        average="macro",
        zero_division=0,
    )
    macro_f1 = multiclass_f1_score(
        probabilities,
        target_values,
        num_classes=num_classes,
        average="macro",
        zero_division=0,
    )
    calibration_error = multiclass_calibration_error(
        probabilities,
        target_values,
        num_classes=num_classes,
        n_bins=calibration_bins,
        norm="l1",
    )
    confusion = multiclass_confusion_matrix(
        probabilities,
        target_values,
        num_classes=num_classes,
    )
    precision_by_class = multiclass_precision(
        probabilities,
        target_values,
        num_classes=num_classes,
        average=None,
        zero_division=0,
    )
    recall_by_class = multiclass_recall(
        probabilities,
        target_values,
        num_classes=num_classes,
        average=None,
        zero_division=0,
    )
    f1_by_class = multiclass_f1_score(
        probabilities,
        target_values,
        num_classes=num_classes,
        average=None,
        zero_division=0,
    )
    support = torch.bincount(target_values, minlength=num_classes)

    values = (
        float(accuracy.item()),
        float(macro_precision.item()),
        float(macro_recall.item()),
        float(macro_f1.item()),
        float(calibration_error.item()),
    )
    if any(not math.isfinite(value) for value in values):
        raise FloatingPointError("TorchMetrics produced a non-finite classification metric")

    return ClassificationReport(
        samples=int(logits.shape[0]),
        accuracy=values[0],
        macro_precision=values[1],
        macro_recall=values[2],
        macro_f1=values[3],
        expected_calibration_error=values[4],
        confusion_matrix=confusion.detach().cpu(),
        precision_per_class=tuple(float(value) for value in precision_by_class.cpu()),
        recall_per_class=tuple(float(value) for value in recall_by_class.cpu()),
        f1_per_class=tuple(float(value) for value in f1_by_class.cpu()),
        support_per_class=tuple(int(value) for value in support.cpu()),
    )

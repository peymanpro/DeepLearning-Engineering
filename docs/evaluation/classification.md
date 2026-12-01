# Multiclass Classification Evaluation

## Scope

`evaluate_multiclass_logits` provides a compact classification report on top of TorchMetrics. It accepts raw model logits and integer targets and returns sample count, accuracy, macro precision/recall/F1, expected calibration error, confusion matrix, per-class scores, and support counts.

The wrapper makes input validation and probability handling explicit. It applies softmax to logits before passing them to metric functions that accept probabilities, so logits whose values happen to lie in the interval [0, 1] are not ambiguously interpreted as probabilities.

## Installation

Install the optional metrics extra alongside the PyTorch runtime:

```bash
python -m pip install -e ".[pytorch,metrics]"
```

## Example

```python
import torch

from deep_learning_engineering.evaluation import evaluate_multiclass_logits

model.eval()
with torch.inference_mode():
    logits = model(features)
    report = evaluate_multiclass_logits(
        logits,
        targets,
        num_classes=3,
        calibration_bins=15,
    )

print(report.accuracy)
print(report.macro_f1)
print(report.expected_calibration_error)
print(report.confusion_matrix)
```

## Metric interpretation

- Accuracy is the fraction of correct predictions.
- Macro precision, recall, and F1 average class-level scores equally, so small classes are not hidden by majority-class volume.
- Per-class support reports the number of true examples for each class.
- The confusion matrix uses true class on rows and predicted class on columns.
- Expected calibration error (ECE) summarizes the discrepancy between confidence and empirical accuracy over probability bins. It depends on the binning protocol and should not be treated as a complete calibration diagnosis.

TorchMetrics supplies the metric implementations. The package wrapper validates shape, dtype, class range, and finite values and converts report-oriented tensors to CPU.

## Limitations

This is a single-batch functional interface, not a distributed/streaming metric accumulator. For very large evaluation sets, accumulate model outputs in a controlled evaluation pipeline or use TorchMetrics stateful metric objects. Multiclass top-1 classification is supported; multilabel, multilabel ranking, segmentation, object detection, regression, threshold tuning, and detailed subgroup/error analysis require separate protocols.

Calibration should be examined with reliability diagrams and class-/subgroup-level analysis before drawing operational conclusions. ECE alone can conceal local miscalibration.

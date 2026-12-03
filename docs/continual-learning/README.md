# Continual Learning

This section documents the current task-sequence evaluation and continual-learning primitives.

- [Evaluation protocol and metrics](evaluation-protocol.md)
- [Reservoir replay memory](replay-memory.md)
- [Diagonal EWC](ewc.md)

## Implemented

- Matrix-based backward transfer (BWT), forward transfer (FWT), and average-forgetting metrics.
- A sequential task runner that accepts task-specific train/validation loaders, records pre-training task baselines, trains tasks in sequence, and evaluates all tasks after each stage.
- Bounded reservoir replay memory with deterministic state restoration for positional tensor inputs or mappings of named tensors; version 2 state loading remains compatible with version 1 tensor-only states.
- Diagonal empirical-Fisher EWC with per-example gradient estimation over the training engine's positional or named-input batch contract, CPU reference/Fisher state, a composable regularization penalty, and checkpoint serialization.
- An executable five-task class-incremental Split-MNIST benchmark comparing naive sequential fine-tuning, Algorithm R reservoir replay, and separate per-task diagonal-EWC constraints under one shared ten-class output head.

The generic task runner does not automatically choose replay or EWC. Callers compose replay samples into task loaders and can supply EWC through the trainer's `training_loss_fn`. The separate Split-MNIST benchmark does orchestrate these strategies and writes per-run model artifacts plus JSON/CSV/Markdown reports with task-by-task accuracy, transfer/forgetting metrics, runtime, sample/step counts, memory use, dataset identity, and configuration provenance.

## Current boundaries

The generic runner remains a protocol scaffold rather than a benchmark-specific orchestration layer. The repository now includes one concrete class-incremental benchmark: five two-class tasks over MNIST digits, global labels, a shared ten-class output head, and no task identity at inference. The benchmark compares naive fine-tuning, uniform reservoir replay, and separately retained per-task diagonal empirical-Fisher EWC constraints; it is not Online EWC. CI uses a synthetic smoke dataset to verify execution, while a full multi-seed run on the official MNIST data and its measured results remain pending. Split-CIFAR-100, class-balanced/cluster/coreset memories, Online EWC, and broader controlled comparisons remain planned. No performance claim is implied by the existence of the harness.
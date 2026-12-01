# Continual Learning

This section documents the current task-sequence evaluation and continual-learning primitives.

- [Evaluation protocol and metrics](evaluation-protocol.md)
- [Reservoir replay memory](replay-memory.md)
- [Diagonal EWC](ewc.md)

## Implemented

- Matrix-based backward transfer (BWT), forward transfer (FWT), and average-forgetting metrics.
- A sequential task runner that accepts task-specific train/validation loaders, records pre-training task baselines, trains tasks in sequence, and evaluates all tasks after each stage.
- Bounded reservoir replay memory with deterministic state restoration.
- Diagonal empirical-Fisher EWC with per-example gradient estimation, CPU reference/Fisher state, a composable regularization penalty, and checkpoint serialization.

The runner does not automatically choose replay or EWC. Callers compose replay samples into task loaders and can supply EWC through the trainer's `training_loss_fn`.

## Current boundaries

The runner is a protocol scaffold, not a standardized benchmark implementation. Split MNIST/CIFAR task adapters, class/domain-incremental protocols, class-balanced/cluster/coreset memories, online EWC consolidation, and controlled multi-seed comparisons of naive/replay/EWC methods remain planned work. No benchmark accuracy or performance claim is made by the presence of these primitives.
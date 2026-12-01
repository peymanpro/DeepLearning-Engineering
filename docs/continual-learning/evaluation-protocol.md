# Continual-Learning Evaluation Protocol

## Accuracy matrix

For a sequence of T tasks, define A[i, j] as the evaluation score on task j after completing training stage i. Rows represent the training stage; columns represent the evaluated task. Record the full matrix, including performance on not-yet-trained tasks, when forward transfer is required.

All scores in a matrix and its baselines must use the same metric, dataset split, and scale. For accuracy, use either fractions or percentages consistently.

## Metrics

The package exposes three matrix-based metrics:

- **Backward transfer (BWT):** average change on earlier tasks after learning later tasks. Positive values indicate improvement; negative values indicate interference.
- **Average forgetting:** average difference between the best post-learning score for each earlier task and its final score.
- **Forward transfer (FWT):** average improvement on a future task before it is trained, relative to a separately measured baseline for that task.

For zero-based task indices, the implementations use:

```text
BWT = mean(A[T-1, j] - A[j, j])                 for j = 0 .. T-2
Forgetting = mean(max(A[k, j], k=j..T-1) - A[T-1, j])
FWT = mean(A[j-1, j] - baseline[j])             for j = 1 .. T-1
```

The functions validate square matrices and finite values. FWT additionally requires one baseline per task. A one-task sequence returns zero for transfer/forgetting because there is no prior or future task to compare.

## Protocol requirements

A score is meaningful only when the experiment records:

- Task order and task boundaries.
- Whether the setting is task-, domain-, or class-incremental.
- Model initialization and optimizer/scheduler configuration.
- Evaluation datasets and splits for every task.
- Replay memory capacity, sampling method, and random seed.
- Number of training examples and optimization steps per task.
- Compute device, software versions, and all relevant random seeds.

Do not compare continual-learning methods using different task orders, memory budgets, training budgets, or evaluation protocols without explicitly reporting those differences.

## Current implementation boundary

The current package provides the matrix-based metrics, a bounded reservoir replay buffer, and diagonal empirical-Fisher EWC. EWC estimates per-example gradients for one reference task, stores CPU reference/Fisher tensors, and exposes a callable quadratic penalty for the training objective. The package does not yet include a benchmark dataset adapter, a task-stream runner, class-balanced replay, coreset selection, online EWC consolidation, or controlled comparisons across continual-learning baselines.

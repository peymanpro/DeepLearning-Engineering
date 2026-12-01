# Continual-Learning Evaluation Protocol

## Accuracy matrix

For a sequence of T tasks, define A[i, j] as the evaluation score on task j after completing training stage i. Rows represent the training stage; columns represent the evaluated task. The package's `run_task_sequence` runner returns this square matrix after training each task in order.

The runner also evaluates every task validation loader before any task has been trained and stores those values separately as `baseline_accuracies`. These baselines are used for forward-transfer calculation. Future-task validation sets are evaluated for reporting only; they must never be used for optimization, early stopping, checkpoint selection, or hyperparameter tuning.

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

## Runner contract

Each `ContinualLearningTask` supplies a unique task identifier and separate PyTorch training and validation DataLoaders. `run_task_sequence(trainer, tasks, epochs_per_task=...)`:

1. Evaluates each task's validation loader before learning begins to record its baseline.
2. Trains the current task for the requested number of epochs using the provided Trainer.
3. Evaluates every task after that stage and appends the row to the accuracy matrix.
4. Returns task identifiers, the matrix, baselines, epoch histories, and derived BWT/FWT/forgetting properties.

The optional epoch callback receives the task identifier and epoch record. The runner does not directly implement rehearsal or regularization; compose replay into the loaders and EWC into the Trainer's `training_loss_fn` when running those experiments.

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

The package provides matrix-based metrics, a sequential task runner, a bounded reservoir replay buffer, and diagonal empirical-Fisher EWC. EWC estimates per-example gradients for one reference task, stores CPU reference/Fisher tensors, and exposes a callable quadratic penalty for the training objective. The package does not yet include standard benchmark dataset adapters, a replay-aware benchmark harness, class-balanced replay, coreset selection, online EWC consolidation, or controlled comparisons across continual-learning baselines.
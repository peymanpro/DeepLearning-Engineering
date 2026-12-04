# Continual-Learning Evaluation Protocol

## Accuracy matrix

For a sequence of T tasks, define A[i, j] as the evaluation score on task j after completing training stage i. Rows represent the training stage; columns represent the evaluated task. The package's `run_task_sequence` runner returns this square matrix after training each task in order.

The generic sequential runner evaluates every task validation loader before any task has been trained and stores those values separately as `baseline_accuracies`. These baselines are used for forward-transfer calculation. Under Protocol A, future-task validation sets are evaluated for reporting only; they must not be used for optimization, early stopping, checkpoint selection, or hyperparameter tuning. The separate EWC tuning study below uses Protocol B and has its own explicit validation-access policy; it does not silently change the generic runner contract.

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

## Implemented class-incremental benchmark: Split-MNIST

The repository also includes the executable benchmark at `benchmarks/continual_learning/split_mnist.py`. It partitions the ten global MNIST classes into five ordered two-class tasks: (0, 1), (2, 3), (4, 5), (6, 7), and (8, 9). Every method uses one shared ten-class output head, preserves the original digit labels, and receives no task identifier at inference. This is a class-incremental protocol.

The benchmark compares:

- **Naive sequential fine-tuning:** train on the current task only.
- **Reservoir replay:** combine current-task examples with samples retained by uniform Algorithm R reservoir sampling. Replay is not class-balanced and processes additional examples.
- **Per-task diagonal EWC:** sum separate diagonal empirical-Fisher constraints estimated after completed tasks. The benchmark retains four constraints for the five-task sequence; it does not implement Online EWC.

For each seed, all strategies share the same initialization seed, task partitions/order, model architecture, optimizer, and current-task epoch budget. Replay's extra examples, optimizer steps, memory and EWC Fisher estimation/runtime/memory are reported separately. The official MNIST training partition is split into task-specific training and validation samples. The official test subsets are used only to report initial baselines and the stage-by-task test accuracy matrix; test metrics do not drive optimization, checkpoint selection, or hyperparameter tuning. A validation accuracy matrix is also retained for diagnostics.

### Seed and partition protocol

The default CLI implements **Protocol A — fixed data partitions**. It calls `load_split_mnist(..., split_seed=42)` once before iterating over run seeds and strategies, then reuses the resulting five task datasets for all runs. The per-class train/validation assignment and the official MNIST test subsets are therefore identical across seeds and strategies. The configured run seeds (11, 22, 33, 44, 55 by default) control model initialization and run-time training, DataLoader, and replay randomness; they do not resample the task partitions.

This protocol makes strategy comparisons paired on the same data and measures training-seed variability conditional on one fixed partition. It does **not** estimate variability from selecting a different train/validation partition. The dataset metadata records the fixed `split_seed` (42). This protocol is the current implementation; changing to seed-dependent partitions would be a distinct benchmark protocol and requires separate reporting.

The default five-seed, three-strategy CLI has now completed a real MNIST execution (15 strategy/seed runs). Under the tested configuration, final average accuracy was 19.61% for naive fine-tuning, 60.51% for reservoir replay, and 19.64% for per-task diagonal EWC. Replay reduced average forgetting relative to the other two methods but still retained substantial forgetting. EWC did not improve retention in this run; this is specific to the tested strength, Fisher budget, model, and training schedule, not a general conclusion about EWC.

The measured report includes the complete accuracy matrices, per-seed results, 95% Student-t intervals, runtime and memory/sample accounting, and provenance: [Split-MNIST five-seed results](../experiments/results/split-mnist-five-seed-2026-12-04.md). The run used Protocol A, so the intervals characterize training-seed variability conditional on the fixed partition and not partition-selection uncertainty. The separate CI smoke test remains synthetic and is not itself an MNIST performance measurement.

## EWC hyperparameter study: Protocol B — validation-only tuning

The EWC diagnostic and sweep harness at benchmarks/continual_learning/ewc_validation_sweep.py is a separate exploratory protocol. It does not change the already published Protocol A results.

### Data-access policy

- Load the official MNIST training partition only (TorchVision train=True).
- Derive the five task-specific train/validation partitions from that training source with fixed split_seed=42.
- Do not load, inspect, score, or report the official MNIST test partition during the sweep.
- Train model weights and estimate Fisher only from the current task training partition.
- After completing task i, evaluate validation only for tasks 1 through i. Future-task validation scores are not computed or used before their task has been trained. The task-specific validation datasets are constructed from the training source up front, but the sweep does not evaluate them early or use them for selection.
- Use a fixed epoch budget for every candidate. Do not select epochs, stop early, or checkpoint-select using validation.

### Paired candidate comparison and selection

All candidate configurations share the same task partitions, task order, model architecture, optimizer, training budget, and configured run seeds. The default grid is EWC strengths 0, 1, 10, and 100 crossed with Fisher budgets 256 and 1024 samples per completed task. The zero-strength configuration is an explicit no-regularization control within the same training path.

The selection rule is declared before the experiment: maximize mean final average validation accuracy across the five tasks; break ties by lower mean validation average forgetting, then lower mean runtime. Report all candidates and all seeds, not only the selected configuration. In addition to the 40 EWC candidate runs (eight configurations × five seeds), run Naive and Algorithm R Replay reference controls once per seed with the same model, optimizer, task partitions, task order, and epoch budget. Compare the selected EWC candidate with both references using paired per-seed differences in final average validation accuracy and average forgetting. Report replay examples, optimizer steps, memory, Fisher estimation time, EWC state bytes, and total runtime so that the strategies' different costs are visible. The sweep records task loss, scaled EWC penalty, total loss, penalty-to-task-loss ratio, separate task/EWC gradient norms and their ratio, gradient cosine similarity, Fisher distributions, Fisher-estimation time, EWC state bytes, and per-task validation accuracy.

The validation accuracy matrix is lower triangular: a cell for a future task at an earlier stage is null, not evaluated. Validation average forgetting and backward transfer are calculated only from observed entries after a task has been learned. This preserves the no-future-validation-peeking rule. The selected EWC configuration and the Naive/Replay controls are evaluated on the same Validation partitions; because EWC selection and the paired comparisons use those same outcomes, the deltas are exploratory and do not represent an independent confirmatory test.

### Interpretation boundary

Protocol B is an exploratory hyperparameter study on the same MNIST training source as the earlier Split-MNIST experiment. The previously published test results have already been inspected, so this sweep is not an independent confirmation of those results. Do not use the published test numbers as a selection criterion, and do not claim independent test confirmation from Protocol B. Confirmatory claims require a distinct untouched dataset or benchmark.

### Measured Protocol B outcome (2026-12-04)

The completed sweep evaluated 40 EWC candidates (four strengths × two Fisher budgets × five seeds) and ten paired reference runs. The predeclared selection rule chose diagonal empirical-Fisher EWC with strength 10 and 256 Fisher samples per completed task.

| Method | Final average validation accuracy | Average validation forgetting |
|---|---:|---:|
| Selected EWC (10, 256) | 19.739% ± 0.073 pp | 99.194% ± 0.025 pp |
| Naive | 19.664% ± 0.053 pp | 99.190% ± 0.020 pp |
| Algorithm R Replay | 58.712% ± 3.633 pp | 50.333% ± 4.503 pp |

The selected EWC run ended at 0% validation accuracy on Tasks 1–4, despite 98.695% on Task 5. Its paired accuracy delta against Naive was +0.075 pp; its paired forgetting delta was +0.004 pp (slightly worse), with a 95% paired Student-t interval that crosses zero for forgetting. Replay retained meaningful accuracy on earlier tasks and was much stronger overall.

For the selected EWC candidate, the penalty/task-loss ratio averaged 0.696 and the EWC/task-gradient-norm ratio averaged 0.549. This indicates a non-zero regularization signal in the measured first-batch-per-epoch probes, but it did not produce retention in this configuration. Four separate per-task Fisher constraints occupied 7.18 MiB of tensor payload; this excludes process RSS and Python overhead.

See the [full measured report](../experiments/results/ewc-validation-only-sweep-2026-12-04.md) and [aggregate CSV](../experiments/results/ewc-validation-only-sweep-summary.csv). The [Sweep #33 artifact](https://github.com/peymanpro/DeepLearning-Engineering/actions/runs/47244392475) contains the detailed per-run/per-epoch JSON and is retained through 2026-12-18 01:39:30 UTC.

The selected configuration and paired comparisons use the same five-seed validation outcomes; selection therefore introduces optimism. Treat this as a scoped negative result for the tested MLP, task order, optimizer, budget, diagonal Fisher estimator and per-task-constraint policy—not a general verdict on EWC. Independent confirmation requires a separate untouched dataset or benchmark.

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

The package provides matrix-based metrics, a generic sequential task runner, a bounded reservoir replay buffer, diagonal empirical-Fisher EWC, and a separate Split-MNIST benchmark harness. EWC estimates per-example gradients for one reference task, stores CPU reference/Fisher tensors, and exposes a callable quadratic penalty for the training objective. The EWC estimator accepts the training engine's positional or named-input `BatchLike` contract, including mappings such as `{"sequences": ..., "lengths": ...}`. The replay buffer accepts either a feature tensor or a mapping of named tensors and returns sampled values with the same structure. Its version 2 state loader remains backward-compatible with version 1 tensor-only states. The benchmark smoke test uses synthetic inputs. Real multi-seed MNIST measurements for Protocol A are published; validation-only EWC tuning under Protocol B is a separate exploratory experiment. Broader datasets, class-balanced replay, coreset selection, and Online EWC remain outstanding.
# Split-MNIST Class-Incremental Benchmark

This benchmark compares three sequential-learning strategies on the conventional five-task Split-MNIST stream:

| Task | Classes |
|---|---|
| 1 | 0, 1 |
| 2 | 2, 3 |
| 3 | 4, 5 |
| 4 | 6, 7 |
| 5 | 8, 9 |

The same MLP and shared ten-class output head are used for every method. Original digit labels are preserved, and task identity is never supplied at inference. This is **class-incremental** evaluation, not task-incremental evaluation.

## Methods

- **Naive:** sequential fine-tuning on the current task only.
- **Replay:** current-task samples plus a fixed-capacity memory populated by the existing `ReservoirReplayBuffer` using Algorithm R reservoir sampling.
- **EWC:** current-task cross-entropy plus the sum of retained per-task diagonal empirical-Fisher penalties from the existing `DiagonalEWC` implementation. A Fisher constraint is estimated after each task that has a successor, so the five-task sequence retains four constraints; no unused Fisher estimate is computed after the final task.

EWC estimates one Fisher constraint after each completed task and retains the constraints separately. This is a multi-constraint diagonal EWC strategy, **not Online EWC consolidation**. During evaluation, the ordinary cross-entropy loss is used without the EWC penalty.

All methods share the same model, initial seed, data partitions, task order, current-task epoch budget, optimizer, and evaluation rules. Replay processes extra examples; those additional samples and its memory budget are reported. The fixed epoch budget is used for model selection, so validation loss is monitored but no test metric selects a checkpoint or changes hyperparameters.

The default CLI follows **Protocol A (fixed data partitions)**: task datasets are constructed once with `split_seed=42` and reused across all run seeds and methods. The run seeds change model initialization and training/DataLoader/replay randomness, not the train/validation partition. Results therefore quantify training-seed variability conditional on this one partition, not partition-selection uncertainty. See the [evaluation protocol](../../docs/continual-learning/evaluation-protocol.md#seed-and-partition-protocol) for the full definition.

## Run

From a clean repository checkout:

```bash
python -m pip install -e ".[pytorch,vision,dev]"
python -m benchmarks.continual_learning.split_mnist \
  --data-dir data/mnist \
  --output-dir artifacts/benchmarks/split-mnist \
  --seeds 11 22 33 44 55 \
  --epochs-per-task 3 \
  --batch-size 128 \
  --replay-capacity 500 \
  --device cpu
```

MNIST is downloaded through TorchVision the first time. Use `--no-download` when the dataset is already cached and the run must remain offline. The standard test partition is not used for optimization. Test accuracy is evaluated after each task to form the task-by-task matrix required for BWT, FWT, and forgetting measurements.

Optional MLflow tracking is available when the tracking extra is installed:

```bash
python -m pip install -e ".[tracking]"
python -m benchmarks.continual_learning.split_mnist \
  --mlflow-uri file:./artifacts/mlruns \
  --seeds 11 22 33 44 55
```

The benchmark writes `results.json`, `results.csv`, `report.md`, and per-run model artifacts under `models/`. Generated results and weights are ignored by Git.

## Reported measures

- Complete stage-by-task test accuracy matrix.
- Initial untrained baseline accuracy per task.
- Final per-task accuracy and average accuracy.
- Backward transfer, forward transfer, and average forgetting.
- Runtime and epoch-level training/validation history.
- Current-task, replay, and total examples processed, plus optimizer-step counts.
- Replay capacity, retained sample count, actual replay samples used, and memory bytes.
- EWC constraint count, Fisher estimation budget, and state bytes.
- Dataset fingerprint, code revision, software environment, configuration, and model artifact path.
- Mean and sample standard deviation across seeds; a Student-t 95% interval when SciPy is installed.

## Measured run (2026-12-04)

The real five-seed benchmark completed all 15 strategy/seed runs on the official TorchVision MNIST dataset.

| Method | Final average accuracy | Average forgetting | Runtime |
|---|---:|---:|---:|
| Naive | 19.61% ± 0.03 pp | 0.9934 ± 0.0005 | 5.491 s |
| Algorithm R replay | 60.51% ± 3.32 pp | 0.4826 ± 0.0413 | 5.772 s |
| Per-task diagonal EWC | 19.64% ± 0.05 pp | 0.9937 ± 0.0004 | 8.024 s |

The values are means ± sample standard deviations across five seeds. The detailed report provides the full matrices, per-seed measurements, confidence intervals, provenance, and memory/compute accounting: [Split-MNIST five-seed results](../../docs/experiments/results/split-mnist-five-seed-2026-12-04.md). The executed workflow is [47228151574](https://github.com/peymanpro/DeepLearning-Engineering/actions/runs/47228151574).

## Validation-only EWC diagnostics

The repository includes a separate exploratory EWC sweep at benchmarks/continual_learning/ewc_validation_sweep.py. It uses only the official MNIST training partition and never loads the official test split. It measures the task-loss and scaled EWC-penalty components, their ratios, separate gradient norms, Fisher distributions, Fisher-estimation runtime, and EWC memory. The default grid crosses four strengths (0, 1, 10, 100) with two Fisher budgets (256, 1024) over five run seeds, plus five-seed Naive and Algorithm R Replay reference runs for paired validation-only comparisons.

The selection rule is fixed before execution: maximize mean final average validation accuracy, then use lower validation forgetting and runtime as tie-breaks. Future-task validation scores are not computed or used before their task is trained. The selected EWC configuration is compared with Naive and Replay using paired per-seed differences in average accuracy and forgetting; replay examples, optimizer steps, and memory are reported. This study is exploratory and is not an independent confirmation of the previously published test results.

### Measured sweep outcome

The completed 50-run study selected EWC strength 10 with Fisher budget 256. Final average validation accuracy was 19.739% ± 0.073 pp with 99.194% ± 0.025 pp average forgetting. Naive reached 19.664% ± 0.053 pp with 99.190% ± 0.020 pp forgetting. Algorithm R Replay reached 58.712% ± 3.633 pp with 50.333% ± 4.503 pp forgetting.

The selected EWC configuration had zero final validation accuracy on Tasks 1–4. Its small +0.075 pp paired accuracy difference versus Naive did not translate into better forgetting; the paired forgetting difference was +0.004 pp (slightly worse). Replay remained much stronger. The measured penalty/task-loss ratio (0.696) and EWC/task-gradient-norm ratio (0.549) were non-zero, but the tested EWC configuration still failed to retain earlier tasks.

- [Full EWC validation-only results](../../docs/experiments/results/ewc-validation-only-sweep-2026-12-04.md)
- [Aggregate candidate/reference CSV](../../docs/experiments/results/ewc-validation-only-sweep-summary.csv)
- [Workflow #33 and detailed raw artifact](https://github.com/peymanpro/DeepLearning-Engineering/actions/runs/47244392475) (retained through 2026-12-18 01:39:30 UTC).

This remains an exploratory result on a fixed MNIST training/validation partition. Because selection and paired comparisons use the same validation outcomes, the EWC-versus-Naive accuracy difference is optimistic and is not independent confirmation. The official MNIST test partition was not loaded or evaluated by this sweep.

## Scientific limitations

Split-MNIST is one small benchmark and does not establish general continual-learning performance. The MLP is an intentionally modest baseline. Diagonal EWC ignores parameter correlations and depends on a finite-sample Fisher estimate. Reservoir replay is uniform over the observed stream and does not enforce class-balanced memory. Replay processes more examples than the naive and EWC strategies, and that difference is reported explicitly.

CI does not download MNIST. It runs a small synthetic smoke test over the same five-task protocol to verify that replay and EWC actually affect training and that the evaluation matrix and outputs are generated.

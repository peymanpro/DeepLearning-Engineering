# Reproducible Benchmarks

## Tabular classification benchmark

The repository includes an executable repeated-seed tabular classification benchmark using the Breast Cancer Wisconsin (Diagnostic) dataset distributed with scikit-learn.

The benchmark is intentionally separate from reusable package modules. It exercises the existing tabular preprocessing and experiment runner rather than duplicating training, splitting, model artifact, or validation-selection logic.

Run it from a repository checkout:

```bash
python -m pip install -e ".[pytorch,tabular,dev]"
python -m benchmarks.tabular_classification.run \
  --output-dir artifacts/benchmarks/breast-cancer \
  --seeds 11 22 33 44 55 \
  --epochs 40 \
  --batch-size 32
```

The dataset is the UCI Breast Cancer Wisconsin (Diagnostic) dataset (569 records, 30 numeric features, binary target; DOI 10.24432/C5DW2B). The benchmark uses the copy bundled with scikit-learn, so the default execution does not download the data. The report retains source attribution and the source dataset's CC BY 4.0 licensing information.

## Evaluation protocol

Each seed generates its own stratified train/validation/test partition. The default fractions are 65%, 15%, and 20%. The tabular preprocessing pipeline is fitted only on the training rows, then reused for validation and test rows.

The benchmark trains the same MLP architecture and optimizer configuration under a fixed epoch and batch budget for each seed. The experiment runner selects the checkpoint with minimum validation loss. The test DataLoader is not supplied to the training or selection lifecycle; it is evaluated once after the selected checkpoint is restored.

Results include:

- Dataset/schema fingerprint and dataset identity/version.
- Code revision, Python, NumPy, pandas, scikit-learn, PyTorch, platform, and device metadata.
- Per-seed configuration, selected epoch, validation/test metrics, elapsed training time, partition counts, and inference artifact path.
- JSON and CSV records plus a Markdown report.
- Mean and sample standard deviation across seeds; a two-sided 95% Student-t interval for the mean when at least two valid runs are available.

The confidence interval describes variability across the configured random seeds only. It does not account for population sampling uncertainty or model-selection uncertainty. It should be interpreted cautiously when using a small number of seeds.

## Split-MNIST class-incremental benchmark

A second executable benchmark compares naive sequential fine-tuning, uniform Algorithm R reservoir replay, and separate per-task diagonal empirical-Fisher EWC constraints over five MNIST tasks: (0, 1), (2, 3), (4, 5), (6, 7), and (8, 9). It uses global digit labels, one shared ten-class output head, and no task identity at inference. It is a class-incremental experiment, not a task-incremental one.

Run from a repository checkout:

```bash
python -m pip install -e ".[pytorch,vision,dev]"
python -m benchmarks.continual_learning.split_mnist \\
  --data-dir data/mnist \\
  --output-dir artifacts/benchmarks/split-mnist \\
  --seeds 11 22 33 44 55 \\
  --epochs-per-task 3 \\
  --batch-size 128 \\
  --replay-capacity 500 \\
  --device cpu
```

TorchVision downloads the official MNIST dataset on first run unless it is already cached. Use `--no-download` for offline execution with a populated cache. The default configuration runs five seeds across three strategies (15 strategy/seed runs). Each strategy shares the same initial seed, data partitions, task order, model architecture, optimizer, and current-task epoch budget. Replay uses a fixed-capacity uniform reservoir and processes extra examples; those additional samples and optimizer steps are reported. EWC retains separate Fisher constraints from completed tasks and includes their estimation budget and state size in its report; it is not Online EWC.

**Seed and partition protocol (Protocol A — fixed data partitions):** The default CLI calls `load_split_mnist(..., split_seed=42)` once before the strategy/seed loops. The resulting task datasets are reused for every configured run. Therefore, the per-class train/validation assignments and official MNIST test subsets remain fixed across all five run seeds and all three strategies. The run seeds (11, 22, 33, 44, 55 by default) control model initialization and run-time training, DataLoader, and replay randomness; they do not resample the task partitions. This design supports paired comparisons between strategies on identical data and measures run-to-run training variability conditional on one fixed partition. It does **not** measure uncertainty due to choosing a different train/validation partition. The dataset metadata records `split_seed: 42`.

The official MNIST test partitions are used for initial baseline and stage-by-task reporting only. Training uses the task-specific training partitions, with separate validation partitions. The benchmark writes `results.json`, `results.csv`, `report.md`, and per-run model artifacts locally; outputs are not committed. CI runs a small synthetic smoke case against the same five-task harness and does not download MNIST.

## Measured Split-MNIST run (2026-12-04)

A real five-seed execution completed on the official TorchVision MNIST dataset. The run covered all 15 strategy/seed combinations and produced the full JSON/CSV outputs and per-run model artifacts.

| Method | Final average accuracy | BWT | FWT | Average forgetting | Runtime |
|---|---:|---:|---:|---:|---:|
| Naive | 19.61% ± 0.03 pp | -0.9934 | -0.1021 | 0.9934 | 5.491 s |
| Algorithm R replay | 60.51% ± 3.32 pp | -0.4826 | -0.1021 | 0.4826 | 5.772 s |
| Per-task diagonal EWC | 19.64% ± 0.05 pp | -0.9937 | -0.1021 | 0.9937 | 8.024 s |

Values are means and sample standard deviations across five run seeds. The full report includes 95% Student-t intervals, every stage-by-task accuracy matrix, per-seed values, runtime metadata, and replay/EWC resource accounting: [Split-MNIST five-seed results](results/split-mnist-five-seed-2026-12-04.md).

The benchmark used Protocol A (one fixed task partition with `split_seed=42`) for paired comparisons. These intervals describe variation across run seeds conditional on that partition; they do not measure partition-selection uncertainty. The EWC result is a negative result for the tested configuration (`strength=10`, at most 256 Fisher samples per completed task), not evidence that EWC is generally ineffective.

- Workflow run: [47228151574](https://github.com/peymanpro/DeepLearning-Engineering/actions/runs/47228151574)
- Executed code revision: `db09bbf23c161d4952079a002dff57ca7aa0cae6`
- [Downloadable benchmark artifact](https://github.com/peymanpro/DeepLearning-Engineering/actions/runs/47228151574/artifacts/15785540983) (GitHub Actions retention through 2026-12-17).

## EWC validation-only tuning study

The separate EWC diagnostic sweep is implemented at benchmarks/continual_learning/ewc_validation_sweep.py. It loads only the official MNIST training partition, makes fixed task-specific train/validation splits, and never opens or scores the official test partition. Future-task validation data are evaluated only after their task has been trained.

Run the default five-seed, eight-configuration EWC grid plus two five-seed reference controls (Naive and Algorithm R Replay), for 50 runs in total:

```bash
python -m pip install -e ".[pytorch,vision,dev]"
python -m benchmarks.continual_learning.ewc_validation_sweep \
  --data-dir data/mnist \
  --output-dir artifacts/benchmarks/ewc-validation-sweep \
  --seeds 11 22 33 44 55 \
  --ewc-strengths 0 1 10 100 \
  --fisher-budgets 256 1024 \
  --epochs-per-task 3 \
  --batch-size 128 \
  --replay-capacity 500 \
  --split-seed 42
```

The selection rule is predeclared: maximize mean final average validation accuracy; break ties by lower validation average forgetting, then lower runtime. Every EWC candidate and seed is reported. Naive and Algorithm R Replay are run once per seed with the same partitions, initialization seeds, architecture, optimizer, and epoch budget. The selected EWC candidate is compared with both references using paired per-seed validation differences. The diagnostic probes separate task loss, scaled EWC penalty, total loss, penalty-to-task-loss ratio, separate task/EWC gradient norms, their ratio and cosine similarity. Fisher summaries, estimation time, memory, replay samples, optimizer steps, and validation accuracy matrices are also retained. Because the selected candidate is chosen on these same Validation outcomes, the paired differences are exploratory and can be optimistic.

The sweep is exploratory and does not independently confirm the earlier test-set results. The official test partition is not loaded by this harness. See the Protocol B definition in the [continual-learning evaluation protocol](../continual-learning/evaluation-protocol.md).

### Measured Protocol B results (2026-12-04)

The real-data run completed all **50 executions**: eight EWC configurations × five seeds (40 runs), plus five Naive and five Algorithm R Replay reference runs. The predeclared rule selected **strength=10, Fisher budget=256**.

| Method/configuration | Final average validation accuracy | Average validation forgetting | Runtime |
|---|---:|---:|---:|
| Selected EWC (10, 256) | 19.739% ± 0.073 pp | 99.194% ± 0.025 pp | 5.882 s |
| Naive | 19.664% ± 0.053 pp | 99.190% ± 0.020 pp | 3.528 s |
| Algorithm R Replay | 58.712% ± 3.633 pp | 50.333% ± 4.503 pp | 3.597 s |

The selected EWC's paired validation accuracy difference versus Naive was only **+0.075 pp** (95% Student-t CI [ +0.002, +0.147 ]), while its paired forgetting difference was **+0.004 pp** (CI [ -0.018, +0.027 ]). It finished with zero validation accuracy on Tasks 1–4 and 98.695% on Task 5. Replay retained 83.649%, 53.019%, 14.245%, and 44.204% on Tasks 1–4 respectively. These outcomes show that the tested EWC grid did not prevent catastrophic forgetting; Replay was substantially stronger.

For the selected EWC configuration, the mean penalty/task-loss ratio was 0.696 and the EWC/task-gradient-norm ratio was 0.549 (first-batch probes at each epoch). Fisher estimation averaged 0.820 s; four separate task constraints retained 7,524,672 tensor-payload bytes (7.18 MiB). These bytes exclude Python and process-memory overhead. Runtime measurements are specific to the GitHub-hosted CPU runner.

- [Full measured EWC report](results/ewc-validation-only-sweep-2026-12-04.md)
- [Permanent aggregate CSV](results/ewc-validation-only-sweep-summary.csv)
- [Sweep workflow #33 and raw JSON/CSV artifact](https://github.com/peymanpro/DeepLearning-Engineering/actions/runs/47244392475) (artifact retention through 2026-12-18 01:39:30 UTC).
- The repository CI run #334 passed all five jobs; the Python 3.12 PyTorch job passed 181 tests, skipped one CUDA-dependent test, and built both distributions: [workflow #334](https://github.com/peymanpro/DeepLearning-Engineering/actions/runs/47244392406).

The positive EWC-minus-Naive accuracy delta is exploratory and likely optimistic because the same five-seed validation outcomes were used to select the best of eight configurations and to calculate paired comparisons. The official MNIST test partition was not loaded or evaluated by Protocol B; these results do not independently confirm the already inspected Protocol A test results.

## Scope and limitations

The tabular benchmark demonstrates a small reproducible experiment path. It is not a broad architecture comparison, a state-of-the-art claim, or clinical validation; it does not establish that the trained model can be used for diagnosis. The Split-MNIST harness demonstrates that the configured methods execute under a documented class-incremental protocol, but Split-MNIST is a small benchmark and cannot establish general continual-learning performance. Real five-seed measurements for both WDBC and Split-MNIST are published in their linked reports. The CI continual-learning smoke test remains synthetic and is not a substitute for the separately executed real MNIST benchmark. Benchmark outputs and model artifacts are generated locally and are not committed.

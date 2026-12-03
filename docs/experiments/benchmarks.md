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

## Scope and limitations

The tabular benchmark demonstrates a small reproducible experiment path. It is not a broad architecture comparison, a state-of-the-art claim, or clinical validation; it does not establish that the trained model can be used for diagnosis. The Split-MNIST harness demonstrates that the configured methods execute under a documented class-incremental protocol, but Split-MNIST is a small benchmark and cannot establish general continual-learning performance. A real five-seed WDBC execution is now published in [the measured results report](results/wdbc-five-seed-2026-12-04.md). The full Split-MNIST real-data execution is still being validated and must not be inferred from the synthetic CI smoke test. Benchmark outputs and model artifacts are generated locally and are not committed.

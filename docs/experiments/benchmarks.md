# Reproducible Benchmarks

## Current benchmark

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

## Scope and limitations

This small tabular benchmark demonstrates an end-to-end reproducible experiment path. It is not a broad architecture comparison, a state-of-the-art claim, or clinical validation. It does not establish that the trained model can be used for diagnosis. Benchmark outputs and model artifacts are generated locally and are not committed.

A separate Split-MNIST benchmark is still required before the repository can claim validated class-incremental continual-learning comparisons.

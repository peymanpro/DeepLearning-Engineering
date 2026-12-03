# Breast Cancer Wisconsin: Five-Seed Tabular Benchmark

**Execution status:** Completed on GitHub Actions using the real scikit-learn bundled dataset.

## Reproduction protocol

| Property | Value |
|---|---|
| Dataset | Breast Cancer Wisconsin (Diagnostic) |
| Dataset source | scikit-learn bundled copy |
| Dataset size | 569 samples, 30 numeric features, 2 classes |
| Dataset license | CC BY 4.0 |
| Dataset DOI | [10.24432/C5DW2B](https://doi.org/10.24432/C5DW2B) |
| Seeds | 11, 22, 33, 44, 55 |
| Split | Stratified 65% / 15% / 20% per seed |
| Preprocessing | Median imputation and standardization fitted on training rows only |
| Model | MLP, hidden dimensions [32, 16], dropout 0.1 |
| Optimizer | AdamW, learning rate 0.001, weight decay 0.0001 |
| Epoch budget | 40 |
| Batch size | 32 |
| Precision / device | FP32 / CPU |
| Model selection | Minimum validation loss |
| Test evaluation | Once after restoring the selected checkpoint |

Each seed creates its own stratified partition. The validation partition selects the checkpoint; the test partition is kept out of training and model selection and evaluated once afterward.

## Per-seed measurements

| Seed | Selected epoch | Validation accuracy | Test accuracy | Test loss | Runtime (s) |
|---:|---:|---:|---:|---:|---:|
| 11 | 15 | 95.35% | 95.61% | 0.1394 | 0.4313 |
| 22 | 40 | 98.84% | 92.98% | 0.1527 | 0.4041 |
| 33 | 30 | 97.67% | 97.37% | 0.0493 | 0.3921 |
| 44 | 39 | 100.00% | 97.37% | 0.0961 | 0.4141 |
| 55 | 39 | 98.84% | 97.37% | 0.0757 | 0.3980 |

Every seed used 369 training, 86 validation, and 114 test rows.

## Aggregate measurements

| Metric | Mean | Sample SD | 95% Student-t CI |
|---|---:|---:|---:|
| Test accuracy | 96.14% | 1.92 percentage points | [93.75%, 98.53%] |
| Test loss | 0.1027 | 0.0432 | [0.0490, 0.1563] |
| Runtime | 0.408 s | 0.015 s | [0.389 s, 0.427 s] |

The interval is calculated across the five configured random seeds using a two-sided Student-t interval for the mean. It summarizes seed-to-seed variation under this benchmark procedure. It does not account for population sampling uncertainty, dataset selection, or model-selection uncertainty. Five seeds are a small sample; interpret the interval cautiously.

## Provenance and artifacts

- Workflow run: [47228151574](https://github.com/peymanpro/DeepLearning-Engineering/actions/runs/47228151574)
- Downloaded output artifact: [wdbc-real-benchmark.zip](https://github.com/peymanpro/DeepLearning-Engineering/actions/runs/47228151574/artifacts/15784079197)
- Code revision recorded by the runner: `db09bbf23c161d4952079a002dff57ca7aa0cae6`
- Python 3.12.16; PyTorch 2.15.0+cpu; NumPy 2.5.5; pandas 3.1.2; scikit-learn 1.9.1
- Device: Linux CPU runner
- Results include `results.json`, `results.csv`, `report.md`, and five per-seed model artifacts. The artifact is retained by GitHub Actions for a limited period; no model weights are copied into the Git repository.

## Interpretation and limitations

This experiment validates the repository's reproducible tabular training and evaluation path on one small, classical dataset. It is not a clinical validation study, does not establish state-of-the-art performance, and does not support diagnostic use. The results are sensitive to the small dataset, per-seed partitions, model configuration, and fixed training budget. They should not be generalized to medical deployment or other datasets.

## Attribution

Wolberg, W., Mangasarian, O., Street, N., and Street, W. (1993). *Breast Cancer Wisconsin (Diagnostic)* [Dataset]. UCI Machine Learning Repository. [https://doi.org/10.24432/C5DW2B](https://doi.org/10.24432/C5DW2B). The source dataset is distributed under CC BY 4.0; retain attribution when redistributing derived benchmark outputs.

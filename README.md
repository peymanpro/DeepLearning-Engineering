# Deep Learning Engineering

A research-informed engineering codebase for building reliable deep learning systems with Python and PyTorch. The project focuses on reusable infrastructure, sound experimental methodology, and verifiable behavior—not on being a tutorial or a collection of from-scratch replacements for established libraries.

![Animated architecture overview](docs/assets/architecture-overview.svg)

> A research-informed, production-oriented PyTorch codebase focused on reliable data pipelines, reproducible training, evaluation, continual learning, and model delivery.

[Architecture](docs/architecture/overview.md) · [Benchmarks](docs/experiments/benchmarks.md) · [Documentation](docs/) · [Roadmap](docs/implementation-roadmap.md)

## Architecture and experiment status

The repository provides reusable implementations and adapters for several model families. **Implementation does not imply that a model family has already been trained in a published benchmark.**

| Model family | Implementation status | Published training evidence |
|---|---|---|
| MLP | Implemented | WDBC tabular classification and class-incremental Split-MNIST |
| GRU / LSTM | Implemented, including variable-length sequence handling | No published benchmark report yet |
| Transformer | Implemented, including padding-mask support | No published benchmark report yet |
| ResNet-18 | Optional TorchVision adapter; ImageNet initialization and frozen-backbone transfer-learning mode | No independent project benchmark report yet |

The benchmark reports currently provide measured, repeated-seed evidence for the MLP-based WDBC and Split-MNIST experiments. See the linked reports for protocols, limitations, and per-run results.

## Scope

The repository is being developed across the deep learning lifecycle:

- Data contracts, validation, preprocessing, and efficient loading.
- Model components and architectures built on PyTorch.
- Reproducible training, evaluation, checkpointing, and recovery.
- Experiment configuration, tracking, and optimization.
- Continual learning, replay strategies, and forgetting analysis.
- Model artifacts, inference, and deployment adapters.
- Mathematical reference implementations only where they provide measurable explanatory, diagnostic, or research value.

## Implemented capabilities

The current codebase contains a first CPU-oriented engineering slice:

- A local CSV tabular classification pipeline with source SHA-256 fingerprinting, train-only numeric imputation/standardization, categorical imputation/one-hot encoding, and inference-time reuse of fitted preprocessing.
- Deterministic random, stratified, group-aware, and chronological two-way or three-way row splits with explicit provenance indices; chronological partitions keep equal timestamps together.
- Validated tensor classification datasets and deterministic PyTorch train/validation loaders, with an optional final held-out test loader.
- Train-only fitted tabular preprocessing reused unchanged for validation, test, and inference data.
- A safe, versioned JSON preprocessing bundle that preserves numeric imputation/scaling, categorical vocabularies, feature order, target-label mapping, and dataset provenance inside tabular model artifacts.
- Configurable PyTorch MLP, GRU/LSTM, and Transformer sequence classifiers, including variable-length padding masks.
- An optional TorchVision ResNet-18 adapter with ImageNet initialization and frozen-backbone transfer-learning mode.
- An optional file-backed RGB image pipeline with train-only augmentation, deterministic validation/test/inference transforms, stratified or caller-group-aware three-way splitting, exact byte-duplicate grouping, content fingerprints, and a versioned preprocessing contract aligned with official ResNet-18 weight presets.
- Exact duplicate grouping is byte-based rather than perceptual; near-duplicate and domain-specific leakage checks remain the caller’s responsibility.
- Optional TorchMetrics-backed multiclass classification reports with macro precision/recall/F1, per-class support, confusion matrix, and expected calibration error.
- A versioned, JSON-serializable experiment configuration and tabular classification runner that seeds the model factory, selects the best validation-loss checkpoint, evaluates the untouched test set once, and writes an inference artifact.
- Optional MLflow tracking adapter integrated with the experiment runner for scalar parameters, full configuration, runtime/split provenance, epoch metrics, final test metrics, and model artifacts.
- Versioned inference artifacts separated from resumable training checkpoints, with restricted weights-only loading and JSON provenance metadata.
- Optional FastAPI tabular, padded-sequence, and artifact-bound RGB image inference adapters with explicit input, output, and resource-limit contracts.
- A reusable training/evaluation engine with a backward-compatible typed batch contract for positional tensors or named tensor inputs (for example sequence plus valid lengths), sample-weighted loss, classification accuracy, schedulers, gradient clipping, epoch callbacks, callable loss composition, finite-value guards, sample-weighted gradient accumulation (including incomplete final windows), and mixed precision (CPU/CUDA BF16 and CUDA FP16 with GradScaler).
- Atomic training checkpoints for model, optimizer, optional scheduler, Python/NumPy/PyTorch RNG states, CUDA RNG states when available, and the training DataLoader generator.
- A CPU regression test comparing interrupted/resumed training with an uninterrupted run under the same runtime.
- A sequential task-learning runner with a stage-by-task accuracy matrix, backward/forward transfer and average-forgetting metrics, bounded reservoir replay memory for tensor or named multi-input samples, and diagonal empirical-Fisher EWC estimation over positional or named model inputs.
- An executable repeated-seed tabular benchmark that reuses the experiment runner, keeps the test partition out of model selection, and writes per-seed artifacts plus JSON/CSV/Markdown reports with dataset, split, code, and runtime provenance.
- An executable class-incremental Split-MNIST benchmark comparing naive sequential fine-tuning, reservoir replay, and separate per-task diagonal-EWC constraints under a shared ten-class output head, with task-by-task accuracy matrices and explicit replay/EWC memory accounting.
- An experimental validation-only EWC sweep harness that records task loss, scaled EWC penalty, total loss, penalty/loss and gradient-norm ratios, Fisher distributions, Fisher-computation time, and EWC state size; it also runs paired Naive and Algorithm R Replay validation controls and reports per-seed EWC-minus-baseline differences without loading the official MNIST test partition.
- Published five-seed Protocol B measurements from 40 EWC candidates and 10 paired Naive/Replay reference runs, including the selected configuration, per-task outcomes, paired differences, confidence intervals, and resource diagnostics. The measured result shows that the tested EWC grid did not prevent forgetting; Replay remained substantially stronger.

These capabilities are intentionally scoped. The tabular pipeline handles local CSV files and dense, small-to-medium numeric/categorical classification data; it is not a distributed ingestion system or a high-cardinality sparse feature pipeline. A final held-out test partition is available when requested, but the caller must keep it out of model selection and threshold tuning. Group and chronological splits prevent specific forms of entity/time leakage. The RGB image pipeline can keep caller-supplied groups intact and prevent byte-identical files from crossing partitions, but it does not infer subject/session identity or detect perceptual and near-duplicate images; domain-specific leakage checks remain the caller's responsibility. EWC is a diagonal single-reference regularizer, and the sequential runner is a protocol scaffold. Real five-seed WDBC and Split-MNIST executions are now published in the benchmark reports linked below; their dataset and protocol limitations remain explicit. Broader continual-learning datasets and baselines remain pending.

## Engineering principles

- Use established libraries for standard tensor, autograd, model, and optimization functionality.
- Build project-specific orchestration and reliability capabilities where they solve concrete problems.
- Keep reusable package code separate from experiments and benchmark protocols.
- Support CPU execution for lightweight tests; treat accelerators as optional runtime capabilities.
- Introduce dependencies only when justified by an implemented use case.
- Require tests, documentation, and reproducibility evidence before describing a capability as complete.

## Technology

Python 3.11–3.14, PyTorch (optional installation extra), NumPy, pandas and scikit-learn (optional tabular extra), TorchMetrics (optional metrics extra), TorchVision (optional vision extra), MLflow (optional tracking extra), FastAPI/Uvicorn (optional serving extra), pytest, Ruff, and mypy. Additional data, metrics, experiment-tracking, model-hub, tuning, and serving libraries will be introduced when their capabilities are implemented.

## Quick start

Create an isolated Python 3.11–3.14 environment, then install the project and its development tools:

```bash
python -m venv .venv
# Activate the environment for your operating system.
python -m pip install --upgrade pip
python -m pip install -e ".[pytorch,tabular,metrics,dev]"
pytest
```

For a platform-specific CPU, CUDA, or accelerator build, install PyTorch using the [official selector](https://pytorch.org/get-started/locally/) and then install the project extras. Add optional integrations only when needed: `vision` for TorchVision, `tracking` for MLflow, and `serving` for FastAPI/Uvicorn. The CI integration job uses the official CPU wheel index.

See [CONTRIBUTING.md](CONTRIBUTING.md) for quality checks and [the documentation](docs/) for implementation contracts.

## Project status

**Early engineering implementation.** The repository includes reusable data/model/training components, tabular experiment orchestration, reproducible benchmark harnesses, continual-learning methods, versioned artifacts, and optional FastAPI adapters for tabular, padded-sequence, and artifact-bound RGB image classification. The latest verified main CI run (#341, on commit `915a8f9469bb334f0816b11932057a7d5760d2c0`) completed all five jobs: four framework-independent jobs on Python 3.11–3.14 and one full CPU-PyTorch integration job on Python 3.12. The PyTorch job passed **181 tests**, skipped one CUDA-dependent test because the runner has no CUDA device, reported one Starlette/httpx deprecation warning, and built both distributions. Ruff, formatting, and full-package Mypy passed. [View the verified workflow](https://github.com/peymanpro/DeepLearning-Engineering/actions/runs/47246384169). The Python matrix does not install PyTorch and therefore does not establish PyTorch compatibility across all four versions. CUDA FP16 and GPU-specific behavior still require accelerator validation.

Not yet implemented: large-scale streaming ingestion; perceptual/near-duplicate detection and domain-specific leakage checks beyond caller-supplied groups and byte-exact duplicates; a standalone CNN family beyond the TorchVision ResNet-18 adapter; controlled optimizer studies and Optuna-based tuning; distributed training; class-balanced/coreset replay and Online EWC; saliency/Grad-CAM; production authentication/observability; and ONNX export/quantization. The repository has published real five-seed WDBC and Split-MNIST benchmark reports, but broader datasets, protocols, and baselines remain future work. CUDA FP16 is implemented but is not exercised by the CPU-only CI job. These remain roadmap work rather than implied functionality.

## Documentation

- [Architecture overview](docs/architecture/overview.md)
- [Data contracts and loading](docs/data-engineering/data-contracts.md)
- [RGB image data pipeline](docs/data-engineering/image-pipeline.md)
- [Training, evaluation, and recovery](docs/training/training-lifecycle.md)
- [Classification metrics and calibration](docs/evaluation/classification.md)
- [Benchmark protocol and measured results](docs/experiments/benchmarks.md)
- [WDBC five-seed results](docs/experiments/results/wdbc-five-seed-2026-12-04.md)
- [Split-MNIST five-seed results](docs/experiments/results/split-mnist-five-seed-2026-12-04.md)
- [EWC validation-only sweep results](docs/experiments/results/ewc-validation-only-sweep-2026-12-04.md)
- [EWC validation sweep summary CSV](docs/experiments/results/ewc-validation-only-sweep-summary.csv)
- [Split-MNIST continual-learning benchmark](benchmarks/continual_learning/README.md)
- [Experiment configuration and runner](docs/experiments/configuration-and-runner.md)
- [MLflow experiment tracking](docs/experiments/mlflow-tracking.md)
- [Portable model artifacts](docs/deployment/model-artifacts.md)
- [FastAPI inference adapter](docs/deployment/fastapi-inference.md)
- [Sequence and image inference adapters](docs/deployment/sequence-and-image-serving.md)
- [Continual-learning documentation](docs/continual-learning/README.md)
- [Implementation roadmap](docs/implementation-roadmap.md)
- [Architecture decision records](docs/decisions/)

## License

This project is licensed under the **MIT License**. See [LICENSE](LICENSE) for the full text.

Copyright (c) 2026 Peyman Salimi.

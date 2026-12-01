# Deep Learning Engineering

A research-informed engineering codebase for building reliable deep learning systems with Python and PyTorch. The project focuses on reusable infrastructure, sound experimental methodology, and verifiable behavior—not on being a tutorial or a collection of from-scratch replacements for established libraries.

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

- Validated tensor classification datasets and deterministic train/validation loaders with explicit split indices.
- A configurable PyTorch MLP classifier.
- A reusable training/evaluation engine with sample-weighted loss, classification accuracy, schedulers, gradient clipping, epoch callbacks, callable loss composition, and finite-value guards before optimizer updates.
- Atomic training checkpoints for model, optimizer, optional scheduler, Python/NumPy/PyTorch RNG states, CUDA RNG states when available, and the training DataLoader generator.
- A CPU regression test comparing interrupted/resumed training with an uninterrupted run under the same runtime.
- Continual-learning metrics (backward transfer, forward transfer, and average forgetting), bounded reservoir replay memory, and diagonal empirical-Fisher EWC.

These capabilities are intentionally narrow. The current data helper is for in-memory IID map-style classification data; it is not a general ingestion, stratification, group-splitting, or time-series pipeline. EWC is a diagonal single-reference regularizer; task-stream orchestration and benchmark comparisons are still pending.

## Engineering principles

- Use established libraries for standard tensor, autograd, model, and optimization functionality.
- Build project-specific orchestration and reliability capabilities where they solve concrete problems.
- Keep reusable package code separate from experiments and benchmark protocols.
- Support CPU execution for lightweight tests; treat accelerators as optional runtime capabilities.
- Introduce dependencies only when justified by an implemented use case.
- Require tests, documentation, and reproducibility evidence before describing a capability as complete.

## Technology

Python 3.11–3.14, PyTorch (optional installation extra), NumPy (development and numerical workflows), pytest, Ruff, and mypy. Additional data, metrics, experiment-tracking, model-hub, tuning, and serving libraries will be introduced when their capabilities are implemented.

## Quick start

Create an isolated Python 3.11–3.14 environment, then install the project and its development tools:

```bash
python -m venv .venv
# Activate the environment for your operating system.
python -m pip install --upgrade pip
python -m pip install -e ".[pytorch,dev]"
pytest
```

For a platform-specific CPU, CUDA, or accelerator build, install PyTorch using the [official selector](https://pytorch.org/get-started/locally/) and then install the project development extra. The CI integration job uses the official CPU wheel index.

See [CONTRIBUTING.md](CONTRIBUTING.md) for quality checks and [the documentation](docs/) for implementation contracts.

## Project status

**Early engineering implementation.** Package foundation, data/model/training/checkpoint vertical slice, continual-learning metrics, bounded replay memory, and diagonal EWC are implemented. CI is configured with a Python compatibility matrix and a dedicated CPU-PyTorch integration job; the latest pull-request run is the source of truth for current validation status.

Not yet implemented: broad real-world data ingestion and leakage controls, CNN/residual/sequence/Transformer architecture coverage, MLflow/Hydra/Optuna integrations, AMP/distributed training, standard continual-learning benchmark task streams and replay comparisons, EWC consolidation strategies, interpretability, model serving, and ONNX deployment. They remain roadmap work rather than implied functionality.

## Documentation

- [Architecture overview](docs/architecture/overview.md)
- [Data contracts and loading](docs/data-engineering/data-contracts.md)
- [Training, evaluation, and recovery](docs/training/training-lifecycle.md)
- [Continual-learning documentation](docs/continual-learning/README.md)
- [Implementation roadmap](docs/implementation-roadmap.md)
- [Architecture decision records](docs/decisions/)

## License

No license has been selected yet. Until one is added, the repository should not be treated as granting permission to reuse, modify, or redistribute its contents.

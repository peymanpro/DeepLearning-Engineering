# Deep Learning Engineering

A research-informed engineering codebase for building reliable deep learning systems with Python and PyTorch. The project focuses on reusable infrastructure, sound experimental methodology, and verifiable behavior—not on being a tutorial or a collection of from-scratch replacements for established libraries.

## Scope

The repository will evolve across the deep learning lifecycle:

- Data contracts, validation, preprocessing, and efficient loading.
- Model components and architectures built on PyTorch.
- Reproducible training, evaluation, checkpointing, and recovery.
- Experiment configuration, tracking, and optimization.
- Continual learning, replay strategies, and forgetting analysis.
- Model artifacts, inference, and deployment adapters.
- Mathematical reference implementations only where they provide measurable explanatory, diagnostic, or research value.

## Engineering principles

- Use established libraries for standard tensor, autograd, model, and optimization functionality.
- Build project-specific orchestration and reliability capabilities where they solve concrete problems.
- Keep reusable package code separate from experiments and benchmark protocols.
- Support CPU execution for lightweight tests; treat accelerators as optional runtime capabilities.
- Introduce dependencies only when justified by an implemented use case.
- Require tests, documentation, and reproducibility evidence before describing a capability as complete.

## Technology

Python, PyTorch (optional installation extra), pytest, Ruff, and mypy. NumPy, data tooling, experiment tracking, model hubs, and serving libraries will be introduced at the point where their capabilities are required.

## Quick start

Requires Python 3.11–3.14.

```bash
python -m venv .venv
# Activate the environment for your operating system.
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
pytest
```

PyTorch is deliberately an optional extra so users can select the correct CPU, CUDA, or platform-specific wheel. See [the official PyTorch installation selector](https://pytorch.org/get-started/locally/). When the default PyPI wheel is suitable, install the extra with:

```bash
python -m pip install -e ".[pytorch,dev]"
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for quality checks and development conventions.

## Project status

**Foundation implementation in progress.** The initial architecture, package metadata, typed package skeleton, smoke test, development tooling configuration, and CI workflow are committed. CI execution and the first end-to-end deep learning workflow are still pending.

The roadmap tracks planned work. A capability is not considered implemented merely because it appears in the roadmap.

## Documentation

- [Architecture overview](docs/architecture/overview.md)
- [Implementation roadmap](docs/implementation-roadmap.md)
- [Architecture decision records](docs/decisions/)

## License

No license has been selected yet. Until one is added, the repository should not be treated as granting permission to reuse, modify, or redistribute its contents.

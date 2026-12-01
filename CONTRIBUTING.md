# Contributing

## Development environment

Use Python 3.11–3.14 and create an isolated environment.

```bash
python -m venv .venv
# Activate the environment using the command for your operating system.
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Install PyTorch for the target platform using the [official installation selector](https://pytorch.org/get-started/locally/). When the default PyPI wheel is appropriate, the project extra can install it:

```bash
python -m pip install -e ".[pytorch,dev]"
```

For a CPU-only CI-like environment, install the development extra first and then install a CPU wheel from the official PyTorch index:

```bash
python -m pip install -e ".[dev]"
python -m pip install "torch>=2.7" --index-url https://download.pytorch.org/whl/cpu
```

## Quality checks

Run the same lightweight checks used by continuous integration:

```bash
ruff check .
ruff format --check .
mypy src/deep_learning_engineering
pytest
python -m build
```

The framework-independent CI matrix validates packaging and quality across the supported Python versions. The PyTorch CPU integration job runs the complete test suite with the optional framework installed.

## Engineering expectations

- Keep changes focused and commits small.
- Add unit and integration tests for behavior and regression risks.
- Prefer established numerical and deep learning libraries over reimplementing standard functionality.
- Keep CPU execution available for lightweight tests.
- Record seeds, configurations, data identity, splits, software versions, and relevant runtime details for experiments.
- Document limitations and measured evidence; do not make unsupported performance or production-readiness claims.
- Introduce dependencies only when a concrete implementation requires them.

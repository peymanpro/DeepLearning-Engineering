# Contributing

## Development environment

Use a supported Python version (3.11–3.14) and create an isolated environment.

```bash
python -m venv .venv
# Activate the environment using the command for your operating system.
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

The PyTorch integration is an optional extra because the correct wheel depends on the operating system and compute platform. Install PyTorch using the official selector at [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/), or install the project's declared extra when the default wheel is suitable:

```bash
python -m pip install -e ".[pytorch,dev]"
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

## Engineering expectations

- Keep changes focused and commits small.
- Add tests for behavior and regression risks.
- Prefer established numerical and deep learning libraries over reimplementing standard functionality.
- Keep CPU execution available for lightweight tests.
- Record seeds, configurations, data identity, and relevant runtime details for experiments.
- Document limitations and measured evidence; do not make unsupported performance or production-readiness claims.
- Introduce dependencies only when a concrete implementation requires them.

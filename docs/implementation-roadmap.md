# Implementation Roadmap

This roadmap describes intended work. A milestone is complete only after its acceptance criteria are met in the repository and validation evidence is available.

## Milestone 0 — Repository foundation

- [x] Add an accurate project overview and architecture boundaries.
- [x] Declare supported Python versions (3.11–3.14).
- [x] Add modern packaging metadata and a src/ package layout.
- [x] Add development dependencies and pytest, Ruff, and mypy configuration.
- [x] Add a typed, importable package and package smoke tests.
- [x] Add a CPU-independent CI quality/build workflow.
- [ ] Confirm the first CI run is green across the supported Python matrix.
- [ ] Select and add a license.

**Exit criteria:** CI passes on the declared Python matrix; a clean environment can install the project and run the quality suite. License selection is a separate repository governance decision and remains open.

## Milestone 1 — Data and model vertical slice

- [ ] Define dataset and batch contracts with explicit shape, dtype, and device expectations.
- [ ] Implement a small, deterministic dataset integration using PyTorch Dataset/DataLoader.
- [ ] Add a baseline PyTorch model and forward/backward tests.
- [ ] Define deterministic train/validation splitting without data leakage.
- [ ] Add a minimal end-to-end CPU training and evaluation run.

**Exit criteria:** a small experiment consumes validated batches, trains a model, and reports evaluation metrics reproducibly.

## Milestone 2 — Reliable training lifecycle

- [ ] Separate train/evaluation steps from orchestration.
- [ ] Add optimizer and scheduler integration.
- [ ] Implement atomic checkpoint save/load for model, optimizer, scheduler, and random states.
- [ ] Prove interrupted-run recovery in an integration test.
- [ ] Add gradient clipping and accumulation only with clear use cases.
- [ ] Capture structured run metadata.

**Exit criteria:** a test proves resumed training restores the required state and continues correctly.

## Milestone 3 — Experiment management and diagnostics

- [ ] Define experiment configuration and baseline conventions.
- [ ] Add metric implementations and tests.
- [ ] Add controlled optimizer and learning-rate experiments.
- [ ] Record measured results, environment, and limitations.
- [ ] Integrate experiment tracking behind a narrow adapter when needed.

**Exit criteria:** at least one experiment can be independently reproduced from documented instructions.

## Milestone 4 — Data engineering and model architectures

- [ ] Add dataset validation, leakage prevention, and preprocessing patterns.
- [ ] Integrate suitable dataset libraries for real data sources.
- [ ] Add CNN and residual-network baselines.
- [ ] Add sequence, attention, and transformer architectures incrementally.
- [ ] Benchmark only under documented, comparable conditions.

## Milestone 5 — Advanced training and optimization

- [ ] Evaluate transfer learning and fine-tuning workflows.
- [ ] Add mixed precision and gradient accumulation with CPU-safe tests.
- [ ] Evaluate distributed training and parameter-efficient fine-tuning when compute and use cases justify them.
- [ ] Add hyperparameter optimization behind reproducible experiment definitions.

## Milestone 6 — Continual learning

- [ ] Define task-stream and evaluation protocols.
- [ ] Implement replay memory with explicit capacity guarantees.
- [ ] Add sequential-task baselines and forgetting metrics (including BWT/FWT where appropriate).
- [ ] Add EWC and compare methods under a fixed protocol.
- [ ] Introduce standard benchmarks when their data and compute requirements are practical.

## Milestone 7 — Deployment and optimization

- [ ] Define model artifact and inference contracts.
- [ ] Add batch inference and a minimal serving adapter.
- [ ] Evaluate serialization and optional ONNX export.
- [ ] Add quantization, monitoring, or API serving only with concrete requirements and tests.

## Prioritization

Prioritize a complete, tested, end-to-end engineering vertical slice over breadth. Use PyTorch and established libraries for standard deep learning primitives; implement project-specific lifecycle, reliability, evaluation, and reproducibility capabilities. Mathematical reference implementations are added only when they provide clear research or diagnostic value.
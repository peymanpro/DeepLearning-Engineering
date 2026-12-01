# Implementation Roadmap

This roadmap describes intended work. A milestone is complete only after its acceptance criteria are met in the repository.

## Milestone 0 — Repository foundation

- [x] Add an accurate project overview.
- [x] Define initial architecture boundaries.
- [ ] Select and document supported Python versions.
- [ ] Add modern packaging metadata and development dependencies.
- [ ] Add linting, typing, formatting, and pytest configuration.
- [ ] Add a minimal importable package and smoke test.
- [ ] Add continuous integration for CPU-only checks.
- [ ] Select and add a license.

**Exit criteria:** a clean environment can install the project and run the complete lightweight quality suite.

## Milestone 1 — Mathematical and NumPy foundations

- [ ] Establish numerical conventions, shape contracts, and dtype policy.
- [ ] Implement selected tensor and activation utilities.
- [ ] Implement a small linear layer and forward pass.
- [ ] Implement backpropagation for a narrowly scoped network.
- [ ] Add finite-difference gradient checking.
- [ ] Document derivations and numerical limitations.

**Exit criteria:** analytical gradients agree with numerical checks within justified tolerances across deterministic test cases.

## Milestone 2 — PyTorch model and data baseline

- [ ] Define minimal model and batch conventions.
- [ ] Add deterministic toy datasets and data splitting utilities.
- [ ] Implement a small MLP baseline.
- [ ] Add shape, gradient-finiteness, and forward/backward tests.

**Exit criteria:** a small CPU experiment trains and evaluates end to end.

## Milestone 3 — Training engine

- [ ] Separate training and evaluation steps from orchestration.
- [ ] Add optimizer and scheduler integration.
- [ ] Add checkpoint save/load and interrupted-run recovery.
- [ ] Add gradient clipping and accumulation where justified.
- [ ] Add structured run metadata and logging.

**Exit criteria:** an integration test proves that a run can resume from a checkpoint and continue with restored state.

## Milestone 4 — Experimental methodology and diagnostics

- [ ] Define experiment specifications and baseline conventions.
- [ ] Add metric implementations and tests.
- [ ] Add controlled optimizer and learning-rate experiments.
- [ ] Record measured results and limitations.
- [ ] Add optional experiment tracking integration.

**Exit criteria:** at least one experiment is independently reproducible from documented instructions.

## Milestone 5 — Architectures and data engineering

- [ ] Add CNN and residual-network examples.
- [ ] Add sequence and attention architectures incrementally.
- [ ] Add dataset validation, leakage prevention, and augmentation patterns.
- [ ] Benchmark only under documented, comparable conditions.

## Milestone 6 — Continual learning

- [ ] Define task-stream and evaluation protocols.
- [ ] Implement replay memory with explicit capacity guarantees.
- [ ] Add sequential-task baselines and forgetting metrics.
- [ ] Add EWC and compare methods under a fixed protocol.
- [ ] Introduce standard benchmarks when their data and compute requirements are practical.

## Milestone 7 — Deployment and optimization

- [ ] Define model artifact and inference contracts.
- [ ] Add batch inference and a minimal serving adapter.
- [ ] Evaluate serialization and optional ONNX export.
- [ ] Add quantization or monitoring only with a concrete use case and tests.

## Prioritization rule

Prefer the smallest next change that removes a real blocker for correctness, reproducibility, or maintainability. Do not implement all roadmap items at once, and do not mark planned work as available.

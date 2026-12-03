# Architecture Overview

## Architectural intent

DeepLearning-Engineering is a Python package for reusable deep learning engineering capabilities, supported by controlled experiments and technical documentation. It is not a tutorial collection and will not reimplement standard tensor, automatic differentiation, model, or optimizer functionality that mature libraries already provide.

The architecture is incremental: introduce a module or interface when an implemented use case needs it. Planned domains are not represented as completed capabilities.

## Current package boundaries

| Package | Responsibility | Current implementation |
|---|---|---|
| data | Dataset contracts, validation, splitting, and loading | CPU tensor classification data; deterministic loaders; two-way and three-way random, stratified, group-aware and chronological splits; train-fitted CSV tabular preprocessing with optional final holdout test and a JSON-only portable inference bundle |
| models | Reusable neural network components | MLP, GRU/LSTM, Transformer encoder, and optional TorchVision ResNet-18 classifier |
| training | Training/evaluation orchestration and recoverable state | Trainer, epoch metrics, schedulers, gradient clipping, mixed precision, accumulation, and atomic checkpoints |
| evaluation | Model quality diagnostics | Optional TorchMetrics multiclass classification reports and calibration error |
| experiments | Versioned run configuration, orchestration, provenance, and tracking | JSON experiment config; tabular classification runner; validation-based model selection; final holdout evaluation; optional MLflow integration |
| continual_learning | Task-sequence evaluation, replay, regularization, and forgetting analysis | Sequential task runner, reservoir replay, diagonal empirical-Fisher EWC, BWT/FWT/average forgetting, and a five-task class-incremental Split-MNIST benchmark harness (real multi-seed results pending) |
| serving | Inference artifact and API boundaries | Versioned state-dict artifacts with JSON provenance and optional FastAPI adapters for tabular tensors, padded sequences, and artifact-bound RGB images |
| utils | Shared runtime utilities | Python/NumPy/PyTorch seed initialization |

This table describes implemented components, not general production readiness. The tabular pipeline is a local dense CSV path; image partitions are stratified but not duplicate-/group-aware; the task runner remains a basic sequential protocol, while Split-MNIST has a separate executable benchmark harness whose real multi-seed results are pending. The FastAPI factories are application-level inference adapters, not public production gateways; authentication, request-body enforcement, rate limiting, concurrency controls, and observability remain deployment responsibilities.

## Dependency direction

- Data contracts and data preparation must not depend on experiment tracking or serving.
- Models depend on PyTorch and narrowly scoped shared utilities. TorchVision is isolated to the optional ResNet adapter.
- Training coordinates models, data, optimization, and evaluation through explicit interfaces.
- Evaluation metrics use established metric libraries where appropriate rather than reimplementing standard metrics.
- Experiments compose the package through explicit factories and contracts; they must not become hidden dependencies of reusable data, model, or training modules.
- Continual-learning algorithms reuse data, model, training, and evaluation contracts.
- Serving consumes model artifacts and inference contracts, not training internals.
- Optional integrations (tabular tooling, metrics, vision, tracking, and serving frameworks) are installed only when needed.

## Framework strategy

PyTorch is the primary framework for tensor operations, automatic differentiation, modules, optimizers, mixed precision, and device execution. These capabilities are used rather than duplicated.

PyTorch is an optional installation extra in the base package metadata so users can choose a platform-appropriate CPU/CUDA/accelerator wheel. Components that require PyTorch document that requirement. TorchVision, pandas/scikit-learn, TorchMetrics, MLflow, and FastAPI/Uvicorn are separated into their own optional extras.

NumPy is used for appropriate numerical/data utilities and optional reproducibility integration. It is not a mandate to implement a second deep learning framework.

## Runtime and reproducibility

CPU is the baseline execution target for lightweight tests and small integration cases. Accelerator availability must be detected or configured explicitly; code must not assume CUDA. CUDA FP16 is implemented but requires hardware-specific execution validation beyond CPU CI.

Experiments should capture configuration, random seeds/states, data identity/splits, software versions, device/runtime information, and relevant artifacts. Exact deterministic behavior can still depend on kernels, devices, and data-loader worker behavior.

## Quality gates

A feature is complete only when implementation, tests, documentation, and validation evidence agree. Performance claims require measured results and a documented protocol. CI status must be based on actual workflow results, not the presence of a workflow file.
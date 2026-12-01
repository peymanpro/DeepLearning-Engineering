# Architecture Overview

## Architectural intent

DeepLearning-Engineering is a Python package for reusable deep learning engineering capabilities, supported by controlled experiments and technical documentation. It is not a tutorial collection and will not reimplement standard tensor, automatic differentiation, model, or optimizer functionality that mature libraries already provide.

The architecture is incremental: introduce a module or interface when an implemented use case needs it. Planned domains are not represented as completed capabilities.

## Current package boundaries

| Package | Responsibility | Current implementation |
|---|---|---|
| data | Dataset contracts, validation, splitting, and loading | CPU tensor classification dataset and deterministic DataLoaders |
| models | Reusable neural network components | Configurable PyTorch MLP classifier |
| training | Training/evaluation orchestration and recoverable state | Trainer, epoch metrics, schedulers, gradient clipping, callable losses, atomic checkpoints |
| continual_learning | Task streams, replay strategies, regularization, and forgetting analysis | Reservoir replay, diagonal empirical-Fisher EWC, and transfer/forgetting metrics |
| utils | Shared runtime utilities | Python/NumPy/PyTorch seed initialization |

The current table describes code that exists today. CNNs, Transformers, broad data ingestion, experiment tracking, serving, and other planned areas are not yet implemented.

## Dependency direction

- Data contracts should remain independent of experiment tracking and serving.
- Models depend on PyTorch and narrowly scoped shared utilities.
- Training coordinates models, data, optimization, and evaluation through explicit interfaces.
- Continual-learning methods reuse data, model, training, and evaluation contracts without owning those packages.
- Experiments compose the package; they must not become hidden dependencies of the package.
- Serving consumes model artifacts and inference contracts, not training internals.
- Optional integrations (tracking, tuning, model hubs, and serving frameworks) sit behind narrow boundaries and are introduced only when required.

## Framework strategy

PyTorch is the primary framework for tensor operations, automatic differentiation, modules, optimizers, and device execution. These capabilities should be used rather than duplicated.

PyTorch is an optional installation extra in the base package metadata. This keeps package installation lightweight and lets users select a platform-appropriate CPU/CUDA/accelerator wheel. Components that require PyTorch import it only when their module is used and document the required extra.

NumPy is used only where appropriate for numerical/data utilities and optional reproducibility integration. It is not a mandate to implement a second deep learning framework.

## Runtime and reproducibility

CPU is the baseline execution target for lightweight tests and small integration cases. Accelerator availability must be detected or configured explicitly; code must not assume CUDA.

Experiments should capture configuration, random seeds/states, data identity/splits, software versions, device/runtime information, and relevant artifacts. Exact deterministic behavior can still depend on kernels, devices, and data-loader worker behavior.

## Quality gates

A feature is complete only when implementation, tests, documentation, and validation evidence agree. Performance claims require measured results and a documented protocol. CI status must be based on actual workflow results, not the presence of a workflow file.

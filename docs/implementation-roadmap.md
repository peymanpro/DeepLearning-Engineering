# Implementation Roadmap

This roadmap describes intended work. A milestone is complete only after its acceptance criteria are met in the repository and validation evidence is available.

## Milestone 0 — Repository foundation

- [x] Add an accurate project overview and architecture boundaries.
- [x] Declare supported Python versions (3.11–3.14).
- [x] Add modern packaging metadata and a src/ package layout.
- [x] Add development dependencies and pytest, Ruff, and mypy configuration.
- [x] Add a typed, importable package and package smoke tests.
- [x] Add CI for the Python compatibility matrix and CPU-PyTorch integration.
- [x] Verify the framework-independent CI matrix on Python 3.11–3.14 and the complete CPU-PyTorch integration job on Python 3.12 (181 passed, 1 CUDA-dependent skip, 1 deprecation warning; 2026-12-04). The matrix does not install PyTorch.
- [ ] Select and add a license.

## Milestone 1 — Data and model vertical slice

- [x] Define validated tensor classification dataset and label contracts.
- [x] Add deterministic train/validation splitting and PyTorch DataLoaders.
- [x] Add a baseline PyTorch MLP classifier.
- [x] Add shape, dtype, finite-value, and batch-contract validation.
- [x] Add an end-to-end CPU training and evaluation test.

**Acceptance:** a small CPU experiment consumes validated batches, trains a model, reports validation metrics, and can evaluate a final untouched test set after model selection.

**Validation evidence (2026-12-04):** [Workflow 47246384169](https://github.com/peymanpro/DeepLearning-Engineering/actions/runs/47246384169) completed all five jobs on the merged main commit. The framework-independent matrix passed on Python 3.11–3.14; the dedicated Python 3.12 CPU-PyTorch job passed the full suite (181 passed, 1 CUDA-dependent skip, 1 deprecation warning), completed full-package Ruff/Mypy checks, and built both wheel and source distributions. The matrix jobs do not install PyTorch, so this is not evidence of PyTorch compatibility on Python 3.11, 3.13, or 3.14.

## Milestone 2 — Reliable training lifecycle

- [x] Separate training and evaluation passes from orchestration.
- [x] Add optimizer and scheduler integration.
- [x] Add optional gradient clipping and epoch callbacks.
- [x] Implement atomic checkpoints for model, optimizer, optional scheduler, and Python/NumPy/PyTorch/CUDA RNG state.
- [x] Preserve the DataLoader shuffle generator when supplied.
- [x] Prove interrupted-run recovery against an uninterrupted CPU run.
- [x] Capture epoch-level loss, classification accuracy, sample counts, batch counts, and learning rate.
- [x] Reject non-finite model outputs, losses, and gradients before optimizer updates.
- [x] Add a typed batch adapter for positional tensor batches and named multi-input batches while preserving the legacy (features, targets) contract.

**Acceptance:** the CPU integration test proves that restored state can continue with the same model result as an uninterrupted run in the same runtime environment.

## Milestone 3 — Experimental methodology and diagnostics

- [x] Define a schema-versioned JSON experiment configuration with validation, round-trip parsing, and atomic persistence.
- [ ] Define shared baseline protocol conventions and multi-run comparison methodology.
- [x] Add baseline training loss and classification accuracy measurements.
- [x] Add accuracy, macro precision/recall/F1, per-class support, confusion matrix, and a binned ECE report through TorchMetrics.
- [ ] Add reliability diagrams, subgroup diagnostics, threshold analysis, and deeper error analysis.
- [ ] Add controlled optimizer and learning-rate experiments.
- [x] Add an optional MLflow adapter for parameters, epoch metrics, run configuration, and artifacts.
- [x] Add a tabular classification runner that seeds model construction, selects the best validation-loss checkpoint, evaluates the held-out test partition once, and writes a versioned model artifact.
- [x] Integrate the experiment runner with optional MLflow logging for configuration, provenance, epoch/final metrics, and model artifacts.
- [x] Add structured runtime, device, library-version, random-seed, dataset, and split-fingerprint metadata capture.
- [ ] Add automatic code-revision detection and configurable scheduler/early-stopping policies.
- [x] Add an executable repeated-seed tabular benchmark harness with per-seed artifacts, dataset/split/runtime provenance, aggregate statistics, and machine-readable reports.
- [x] Execute the five-seed WDBC benchmark on the bundled real dataset and publish per-seed measurements, aggregate statistics, runtime metadata, and limitations ([measured report](experiments/results/wdbc-five-seed-2026-12-04.md)).

## Milestone 4 — Data engineering and model architectures

- [x] Add a local CSV adapter for tabular classification with source SHA-256 fingerprinting.
- [x] Fit numeric imputation/scaling and categorical imputation/one-hot encoding on training rows only; reuse the fitted transform at inference.
- [x] Add stratified, group-aware, and chronological two-way and three-way splitting with explicit source indices.
- [x] Add an optional final held-out test dataset and deterministic test loader for tabular classification.
- [x] Fit all tabular preprocessing and target encoding on training rows only; apply the fitted state to validation, test, and inference data.
- [x] Add deterministic caller-group-aware and exact-byte-duplicate-aware RGB image splitting, with class-coverage and conflicting-label checks ([image pipeline contract](data-engineering/image-pipeline.md#group-aware-splits-and-exact-duplicates)).
- [ ] Add perceptual/near-duplicate detection and domain-specific leakage checks beyond caller-supplied group identifiers, plus large-scale streaming ingestion and sparse/high-cardinality feature handling.
- [x] Add GRU/LSTM sequence classification, including packed variable-length batches.
- [x] Add a TorchVision ResNet-18 adapter with optional pretrained weights and classifier-only fine-tuning.
- [x] Add a PyTorch Transformer-encoder sequence classifier with positional embeddings and padding masks.
- [x] Connect positional and named sequence inputs to the common Trainer batch contract, with integration coverage for GRU, LSTM, and Transformer models.
- [ ] Add CNN baselines beyond pretrained TorchVision architecture adapters, additional residual variants, and deeper Transformer studies.
- [ ] Benchmark only under documented, comparable conditions.

## Milestone 5 — Advanced training and optimization

- [x] Add a pretrained TorchVision ResNet-18 adapter with frozen-backbone/head-only fine-tuning.
- [x] Add CPU BF16 and CUDA FP16 automatic mixed precision; validate CPU BF16 and GradScaler checkpoint state in CI. CUDA FP16 runtime validation remains hardware-dependent.
- [x] Add sample-weighted gradient accumulation, including incomplete final accumulation windows, with an equivalence regression test.
- [ ] Add activation/gradient checkpointing when memory measurements justify it.
- [ ] Evaluate distributed training.
- [ ] Integrate hyperparameter optimization with Optuna.

## Milestone 6 — Continual learning

- [x] Add backward-transfer, forward-transfer, and average-forgetting metrics.
- [x] Add bounded reservoir replay memory with deterministic state restoration.
- [x] Implement diagonal empirical-Fisher EWC and composable penalty integration.
- [x] Serialize EWC state as part of restricted PyTorch checkpoints.
- [x] Support legacy tensor pairs and named multi-input batches in diagonal EWC estimation and reservoir replay; preserve loading of version 1 tensor-only replay states.
- [x] Define the five-task Split-MNIST class-incremental protocol with a shared ten-class output head and global labels.
- [x] Add an executable comparison of naive sequential fine-tuning, reservoir replay, and separate per-task diagonal-EWC constraints.
- [x] Report task-by-task accuracy, BWT/FWT/average forgetting, per-task final accuracy, runtime, replay samples, and replay/EWC memory accounting.
- [x] Execute the real five-seed Split-MNIST benchmark under Protocol A (fixed data partitions) and publish per-seed, accuracy-matrix, statistical, runtime, and memory results ([measured report](experiments/results/split-mnist-five-seed-2026-12-04.md)).
- [x] Add an experimental validation-only EWC sweep harness with per-epoch loss/gradient probes, Fisher distribution and resource diagnostics, plus paired Naive and Algorithm R Replay reference runs under the same seeds and train/validation partitions; the official MNIST test partition is not loaded.
- [x] Execute the predeclared five-seed EWC validation grid (40 EWC candidates + 10 paired Naive/Replay references) and publish candidate-level results, the selected configuration, paired uncertainty, and scientific limitations ([measured report](experiments/results/ewc-validation-only-sweep-2026-12-04.md); [aggregate CSV](experiments/results/ewc-validation-only-sweep-summary.csv)). The selected EWC setting did not reduce forgetting; the result is explicitly scoped to this configuration and is not independent confirmation.
- [ ] Evaluate broader task streams such as Split-CIFAR-100 only with an explicit protocol and comparable resource budgets.
- [ ] Add class-balanced, cluster-based, and coreset replay strategies.
- [ ] Add a mathematically distinct Online-EWC consolidation policy; the current benchmark retains separate per-task diagonal Fisher constraints and does not claim Online EWC.
- [ ] Track task order, memory budget, BWT/FWT, and per-task performance.

## Milestone 7 — Interpretability, deployment, and optimization

- [ ] Add model diagnostics and selected interpretability methods (e.g. saliency and Grad-CAM).
- [x] Define a versioned model artifact with architecture identifier, JSON configuration/provenance, state-dict weights, and restricted loading.
- [x] Add an optional FastAPI multiclass tensor-inference adapter with health and batch-prediction routes.
- [x] Add a versioned JSON-only tabular preprocessing bundle with fitted numeric/categorical state, feature schema, label mapping, fingerprint, and model-artifact integration.
- [x] Add optional FastAPI serving contracts for padded sequence and artifact-bound RGB image classification, including explicit preprocessing/input contracts and application-level limits.
- [ ] Add production authentication/authorization, network-level request limits, concurrency controls, timeouts, and observability integrations.
- [ ] Evaluate ONNX export for models and preprocessing patterns not covered by the current JSON tabular bundle.
- [ ] Add quantization and monitoring only with concrete requirements and tests.

## Prioritization

Prefer complete, tested vertical slices over broad, empty abstractions. Use PyTorch and established libraries for standard deep learning primitives; implement project-specific lifecycle, reliability, evaluation, and reproducibility capabilities. Mathematical reference implementations are added only when they provide clear research or diagnostic value. A roadmap checkbox is not evidence that a feature is production-ready.

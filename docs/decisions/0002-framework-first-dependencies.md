# ADR 0002: Framework-First Dependencies and Optional PyTorch Installation

- **Status:** Accepted
- **Date:** 2026-12-01

## Context

The project is intended to deliver practical deep learning engineering capabilities. Requiring every user to install the same large framework wheel can make installation unnecessarily difficult because PyTorch distributions differ by operating system and compute platform. Reimplementing tensor operations, automatic differentiation, neural network modules, or optimizers would duplicate mature framework functionality.

## Decision

- Use PyTorch as the primary framework for deep learning components.
- Keep PyTorch as an optional package extra in the initial package foundation.
- Document the official installation selector so users can choose CPU, CUDA, or another supported platform wheel.
- Add further dependencies only when an implemented feature requires them.
- Use NumPy for appropriate numerical/data tasks and selected reference checks, not as a parallel framework.
- Keep reusable engineering infrastructure (data contracts, training lifecycle, checkpoint recovery, evaluation, and reproducibility) as the project's principal implementation responsibility.

## Alternatives considered

1. **Make a default PyTorch wheel a mandatory base dependency:** deferred because the appropriate wheel is platform-specific and users should be able to choose the correct compute build.
2. **Reimplement deep learning primitives:** rejected because it duplicates established, optimized, and extensively tested functionality.
3. **Install all anticipated ecosystem libraries immediately:** rejected because unused dependencies increase installation cost, compatibility risk, and maintenance burden.

## Consequences

- The base package remains lightweight.
- PyTorch-dependent modules must clearly document the optional extra they require.
- The framework-independent CI matrix validates packaging without downloading a large framework wheel.
- A dedicated CPU integration job installs the official CPU PyTorch and TorchVision wheels, then validates the complete PyTorch-dependent package, test suite, and distribution build.
- Dependency additions must be justified by concrete features and compatibility evidence.
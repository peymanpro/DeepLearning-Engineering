# ADR 0003: CPU-First PyTorch Integration Testing

- **Status:** Accepted
- **Date:** 2026-12-01

## Context

The base package deliberately keeps PyTorch optional so that package metadata, imports, and development tools remain lightweight. Once package modules depend on PyTorch, those modules still require real automated validation. Skipping all framework tests in the main quality matrix would create a false sense of coverage.

## Decision

Use two complementary CI jobs:

1. A framework-independent Python matrix across the declared supported Python versions. It validates packaging, linting, typing where optional imports are absent, and the base-package test suite.
2. A dedicated Python 3.12 integration job that installs the CPU-only PyTorch wheel and runs the complete test suite, including model, data, training, and checkpoint recovery tests.

The workflow uses the official GitHub-maintained checkout and setup-python actions and installs CPU PyTorch from the official PyTorch wheel index.

## Consequences

- Package installation remains possible without PyTorch.
- PyTorch-dependent features are not accepted without a CPU integration test.
- GPU validation remains a separate capability and is not implied by CPU CI.
- Python version support for the base package does not automatically imply that every optional framework build is available on every Python version.

# ADR 0004: Per-Sample Empirical Fisher Estimation

- **Status:** Accepted
- **Date:** 2026-12-01

## Context

A diagonal EWC implementation needs an importance estimate for each parameter. Squaring a batch-averaged gradient is not equivalent to averaging the squared per-example gradients and can underestimate or otherwise distort the empirical Fisher approximation.

## Decision

Estimate the diagonal empirical Fisher using per-example gradients, accumulated and averaged over the supplied task dataset. Preserve the previous model training/evaluation mode after estimation. Store Fisher and reference parameters on CPU, and allow max_samples to bound the estimation cost.

Expose the EWC penalty as a callable tensor term so it can be composed with a user's task loss without coupling the training engine to a specific continual-learning algorithm.

## Consequences

- The estimator is straightforward to reason about and test against per-example gradient calculations.
- Estimation is more expensive than a vectorized batch-gradient approximation.
- Users must choose a representative task dataset and loss function.
- The current implementation is a diagonal approximation and does not provide online EWC decay or full Fisher structure.

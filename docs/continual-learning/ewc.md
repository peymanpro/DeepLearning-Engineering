# Elastic Weight Consolidation

## Method

Diagonal EWC approximates the previous task's posterior locally with a diagonal empirical Fisher information matrix. It keeps a reference parameter vector and estimates parameter importance from squared per-example gradients of the task loss.

For parameters theta, reference theta-star, diagonal importance F, and regularization strength lambda, the penalty is:

```text
L_total(theta) = L_current(theta) + (lambda / 2) * sum_i F_i * (theta_i - theta-star_i)^2
```

The implementation estimates per-example gradients and averages their squares. It intentionally does not square a batch-averaged gradient, which would produce a different estimator. Estimation is more expensive than ordinary batched training; use max_samples to bound the number of examples.

The estimator accepts the training engine's `BatchLike` contract. Existing DataLoaders yielding `(features, targets)` remain supported, and named-input batches such as `({"sequences": padded_sequences, "lengths": valid_lengths}, targets)` are forwarded to the model as keyword arguments. Fisher gradients are still calculated one example at a time; each named input is sliced consistently with its target. The model's per-module training/evaluation modes are restored after estimation.

## Usage

```python
import torch

from deep_learning_engineering.continual_learning import DiagonalEWC
from deep_learning_engineering.training import Trainer, load_checkpoint, save_checkpoint

# After completing an earlier task:
ewc = DiagonalEWC.estimate(
    model,
    previous_task_loader,
    torch.nn.CrossEntropyLoss(),
    strength=100.0,
    device="cpu",
    max_samples=2_000,
)

criterion = torch.nn.CrossEntropyLoss()


def training_objective(logits, targets):
    return criterion(logits, targets) + ewc.penalty(model)


optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
trainer = Trainer(
    model,
    optimizer,
    criterion,
    training_loss_fn=training_objective,
    device="cpu",
)
trainer.fit(current_train_loader, current_validation_loader, epochs=5)
```

The trainer uses training_loss_fn only during optimization. Validation and scheduler measurements continue to use the unregularized criterion, so an EWC penalty does not distort the current task's validation metric. This callable boundary also allows other task-specific regularizers without coupling the training engine to a particular algorithm.

## State persistence

EWC state contains only tensor state dictionaries and primitive metadata. It can be stored in a training checkpoint and reconstructed:

```python
save_checkpoint(
    "artifacts/task-2.pt",
    model=model,
    optimizer=optimizer,
    epoch=completed_epoch,
    metadata={"ewc": ewc.state_dict()},
)
loaded = load_checkpoint("artifacts/task-2.pt", model=model, optimizer=optimizer)
ewc = DiagonalEWC.from_state_dict(loaded.metadata["ewc"])
```

Only load checkpoints from trusted sources.

## Scope and limitations

This module implements a diagonal empirical-Fisher penalty for one consolidated reference point. It does not implement online EWC decay, full or block-diagonal Fisher matrices, task-boundary detection, task-specific heads, or a full benchmark runner. When preserving multiple previous tasks, sum the corresponding EWC penalties or introduce an explicitly tested consolidation policy.

The estimator expects a scalar per-example loss and currently loops over examples, so it is best suited to small/medium task datasets or capped estimation runs. It is not a claim that EWC alone solves catastrophic forgetting; compare it with naive sequential fine-tuning and replay under the same training budget, task order, and evaluation protocol.

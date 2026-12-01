# Training, Evaluation, and Recovery

## Responsibilities

`Trainer` coordinates a PyTorch model, optimizer, loss function, data loaders, and an explicit compute device. Model definitions and dataset implementations remain outside the training engine.

The engine provides:

- Separate training and evaluation passes.
- Sample-weighted mean loss aggregation.
- Classification accuracy when logits are two-dimensional and targets are one-dimensional.
- Optional gradient-norm clipping.
- Optional learning-rate scheduler integration, including `ReduceLROnPlateau`.
- Epoch records and a callback for checkpointing or external reporting.
- An optional `training_loss_fn` for regularization terms that must apply only during optimization.

The base loss function must return a scalar mean loss. If a separate training objective is supplied, its scalar loss is reported for training epochs, while validation and scheduler measurements continue to use the base loss. The built-in accuracy field is a classification metric; it is omitted for outputs that do not match the supported classification shape.

## Precision and gradient accumulation

The trainer defaults to full precision (`fp32`). Automatic mixed precision is explicit:

- `bf16` uses autocast on CPU or supported CUDA devices and does not use a gradient scaler.
- `fp16` is CUDA-only and uses a `torch.amp.GradScaler`; CPU FP16 is rejected rather than silently falling back.
- `accumulate_grad_batches` delays optimizer updates and normalizes gradients by the actual number of samples in the accumulation window. A final incomplete window is flushed correctly.

```python
trainer = Trainer(
    model,
    optimizer,
    torch.nn.CrossEntropyLoss(),
    device="cpu",
    precision="bf16",
    accumulate_grad_batches=4,
)
```

For CUDA FP16, pass `scaler=trainer.scaler` to both `save_checkpoint` and `load_checkpoint` so loss-scaling state is recovered with the optimizer and model. The project tests CPU BF16 and scaler state serialization; the CUDA FP16 execution path still requires validation on suitable hardware.

## Training

```python
import torch

from deep_learning_engineering.models import MLPClassifier
from deep_learning_engineering.training import Trainer

model = MLPClassifier(input_dim=12, num_classes=3)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
trainer = Trainer(
    model,
    optimizer,
    torch.nn.CrossEntropyLoss(),
    device="cpu",
    grad_clip_norm=1.0,
)

history = trainer.fit(
    train_loader,
    validation_loader,
    epochs=10,
)
```

The example assumes that the two loaders have already been created using a suitable split for the dataset. Device availability is checked explicitly. CPU is the baseline; accelerator execution is opt-in. Regularizers that should not affect validation metrics can be supplied separately through `training_loss_fn`.

## Checkpoint contract

Checkpoints persist:

- Model and optimizer state dictionaries.
- Optional scheduler state.
- Completed epoch and caller-supplied metadata.
- Python, NumPy (when installed), and PyTorch random-number-generator states.
- CUDA RNG states when CUDA is available.
- The training DataLoader generator state when supplied.

Writes are atomic: a temporary file is written in the destination directory and replaced into place only after serialization completes. This avoids exposing a partially written checkpoint as the latest checkpoint.

```python
import torch

from deep_learning_engineering.training import load_checkpoint, save_checkpoint

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)
generator = train_loader.generator


def save_epoch(record):
    save_checkpoint(
        "artifacts/latest.pt",
        model=trainer.model,
        optimizer=trainer.optimizer,
        epoch=record.epoch,
        scheduler=scheduler,
        metadata={"experiment": "baseline-mlp"},
        data_loader_generator=generator,
        scaler=trainer.scaler,
    )


history = trainer.fit(
    train_loader,
    validation_loader,
    epochs=10,
    scheduler=scheduler,
    on_epoch_end=save_epoch,
)

# In a resumed process, recreate the same model, optimizer, scheduler,
# dataset split, and loader configuration before restoring state.
loaded = load_checkpoint(
    "artifacts/latest.pt",
    model=trainer.model,
    optimizer=trainer.optimizer,
    scheduler=scheduler,
    data_loader_generator=generator,
    scaler=trainer.scaler,
)
next_history = trainer.fit(
    train_loader,
    validation_loader,
    epochs=5,
    start_epoch=loaded.epoch + 1,
    scheduler=scheduler,
    on_epoch_end=save_epoch,
)
```

A resumed run must reconstruct the same model and optimizer definitions and use the same dataset version, split, and loader configuration. Checkpoint state alone cannot recover external data, code, environment, or preprocessing artifacts. Store their identifiers in metadata.

## Security and durability

The loader explicitly uses PyTorch's restricted `weights_only=True` mode and stores state dictionaries instead of serializing Python model classes. This reduces exposure to unrestricted pickle execution, but does not make arbitrary checkpoint files safe: only load trusted artifacts and apply normal storage access controls.

Atomic rename protects against incomplete writes on the same filesystem; it is not a distributed checkpoint protocol and does not guarantee durability against every storage failure.

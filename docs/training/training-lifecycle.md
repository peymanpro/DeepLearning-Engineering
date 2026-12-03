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
- Backward-compatible tensor batches and structured keyword inputs for sequence and other multi-input models.

## Batch and model-input contract

The trainer accepts either the legacy `(features, targets)` output or a `Batch` value. A tuple whose first element is a mapping is also supported:

```python
from torch.utils.data import DataLoader

from deep_learning_engineering.training import Batch, Trainer

# A Dataset may yield ({"sequences": sequence, "lengths": length}, target).
# PyTorch's default collation batches each named tensor independently.
train_loader = DataLoader(sequence_dataset, batch_size=32, shuffle=True)
validation_loader = DataLoader(validation_dataset, batch_size=32)

# The named keys are passed as keyword arguments to model.forward.
trainer = Trainer(model, optimizer, torch.nn.CrossEntropyLoss())
history = trainer.fit(train_loader, validation_loader, epochs=10)

# A custom collate function may instead return Batch(inputs=..., targets=...).
```

`Batch.inputs` is either one tensor, passed positionally to the model, or a non-empty mapping of tensor keyword arguments, expanded into `model(**inputs)`. `Batch.targets` is kept separate and passed only to the loss function. All inputs and targets must have a non-empty, matching batch dimension. The batch adapter moves every tensor to the configured device and preserves integer sequence-length dtypes.

This keeps the training lifecycle independent of model-specific input names. For example, `RecurrentSequenceClassifier` and `TransformerSequenceClassifier` accept `sequences` and `lengths`; the trainer does not need special cases for either architecture. Existing tensor-based MLP, tabular, and image adapters continue to use their original positional call.

## Precision and gradient accumulation

The trainer defaults to full precision (`fp32`). Automatic mixed precision is explicit:

- `bf16` uses autocast on CPU or supported CUDA devices and does not use a gradient scaler.
- `fp16` is CUDA-only and uses a `torch.amp.GradScaler`; CPU FP16 is rejected rather than silently falling back.
- `accumulate_grad_batches` delays optimizer updates and normalizes gradients by the actual number of samples in the accumulation window. A final incomplete window is flushed correctly for either input contract.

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

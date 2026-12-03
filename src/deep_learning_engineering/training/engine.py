"""Small, composable PyTorch training and evaluation engine."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Literal, TypeAlias, cast

import torch
from torch import Tensor, nn
from torch.amp import GradScaler
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler, ReduceLROnPlateau
from torch.utils.data import DataLoader

ModelInputs: TypeAlias = Tensor | Mapping[str, Tensor]
"""A positional feature tensor or named keyword tensors for a model forward call."""

Precision: TypeAlias = Literal["fp32", "fp16", "bf16"]


@dataclass(frozen=True, slots=True)
class Batch:
    """A model input payload and its target tensor.

    A plain tensor is passed positionally to the model. A mapping is expanded
    as keyword arguments, allowing inputs such as
    `{"sequences": padded, "lengths": lengths}` without coupling the trainer
    to a particular model architecture.
    """

    inputs: ModelInputs
    targets: Tensor

    def __post_init__(self) -> None:
        if not isinstance(self.targets, Tensor):
            raise TypeError("targets must be a torch.Tensor")
        if self.targets.ndim < 1:
            raise ValueError("targets must include a batch dimension")
        batch_size = int(self.targets.shape[0])
        if batch_size < 1:
            raise ValueError("batch must contain at least one sample")

        input_tensors: tuple[Tensor, ...]
        if isinstance(self.inputs, Tensor):
            input_tensors = (self.inputs,)
        elif isinstance(self.inputs, Mapping):
            if not self.inputs:
                raise ValueError("named model inputs must not be empty")
            for name, value in self.inputs.items():
                if not isinstance(name, str) or not name:
                    raise TypeError("model input names must be non-empty strings")
                if not isinstance(value, Tensor):
                    raise TypeError(f"model input {name!r} must be a torch.Tensor")
            input_tensors = tuple(self.inputs.values())
        else:
            raise TypeError("inputs must be a tensor or a mapping of tensor keyword arguments")

        for value in input_tensors:
            if value.ndim < 1:
                raise ValueError("every model input must include a batch dimension")
            if int(value.shape[0]) != batch_size:
                raise ValueError("all model inputs and targets must have the same batch size")

    @classmethod
    def from_data_loader_output(cls, raw_batch: object) -> Batch:
        """Adapt a legacy pair or an already structured batch.

        Existing DataLoaders yielding `(features, targets)` remain supported.
        A DataLoader may also yield `(mapping_of_model_inputs, targets)`, or
        yield a `Batch` directly when a custom collate function is used.
        """

        if isinstance(raw_batch, cls):
            return raw_batch
        if not isinstance(raw_batch, (tuple, list)) or len(raw_batch) != 2:
            raise ValueError("each batch must be Batch or contain exactly (model_inputs, targets)")
        inputs, targets = raw_batch
        if not isinstance(targets, Tensor):
            raise TypeError("batch targets must be a torch.Tensor")
        if not isinstance(inputs, Tensor) and not isinstance(inputs, Mapping):
            raise TypeError("batch model inputs must be a tensor or a mapping of tensors")
        return cls(inputs=cast(ModelInputs, inputs), targets=targets)

    def to(
        self,
        device: str | torch.device,
        *,
        non_blocking: bool = True,
    ) -> Batch:
        """Return a copy with every model input and target moved to one device."""

        if isinstance(self.inputs, Tensor):
            moved_inputs: ModelInputs = self.inputs.to(device, non_blocking=non_blocking)
        else:
            moved_inputs = {
                name: value.to(device, non_blocking=non_blocking)
                for name, value in self.inputs.items()
            }
        return Batch(
            inputs=moved_inputs,
            targets=self.targets.to(device, non_blocking=non_blocking),
        )

    def call_model(self, model: nn.Module) -> Tensor:
        """Invoke a model using the positional or named input contract."""

        if isinstance(self.inputs, Tensor):
            output = model(self.inputs)
        else:
            output = model(**dict(self.inputs))
        if not isinstance(output, Tensor):
            raise TypeError("classification models must return a torch.Tensor of logits")
        return output


BatchLike: TypeAlias = Batch | tuple[ModelInputs, Tensor]


@dataclass(frozen=True, slots=True)
class EpochMetrics:
    """Sample-weighted metrics produced by one pass over a data loader."""

    loss: float
    accuracy: float | None
    samples: int
    batches: int


@dataclass(frozen=True, slots=True)
class EpochRecord:
    """Training and validation measurements for one epoch."""

    epoch: int
    train: EpochMetrics
    validation: EpochMetrics
    learning_rate: float


class Trainer:
    """Train and evaluate a PyTorch model with explicit device and optimizer control."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        loss_fn: Callable[[Tensor, Tensor], Tensor],
        *,
        training_loss_fn: Callable[[Tensor, Tensor], Tensor] | None = None,
        device: str | torch.device = "cpu",
        grad_clip_norm: float | None = None,
        precision: Precision = "fp32",
        scaler: GradScaler | None = None,
        accumulate_grad_batches: int = 1,
    ) -> None:
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        if self.device.type == "mps":
            mps_backend = getattr(torch.backends, "mps", None)
            if mps_backend is None or not mps_backend.is_available():
                raise RuntimeError("MPS was requested but is not available")
        if grad_clip_norm is not None and (
            not math.isfinite(grad_clip_norm) or grad_clip_norm <= 0.0
        ):
            raise ValueError("grad_clip_norm must be finite and greater than zero")
        if precision not in ("fp32", "fp16", "bf16"):
            raise ValueError("precision must be one of: fp32, fp16, bf16")
        if precision == "fp16" and self.device.type != "cuda":
            raise ValueError("fp16 automatic mixed precision currently requires a CUDA device")
        if precision == "bf16" and self.device.type not in ("cpu", "cuda"):
            raise ValueError("bf16 automatic mixed precision supports CPU or CUDA devices")
        if (
            precision == "bf16"
            and self.device.type == "cuda"
            and not torch.cuda.is_bf16_supported()
        ):
            raise RuntimeError("the selected CUDA device does not support bfloat16")
        if scaler is not None and precision != "fp16":
            raise ValueError("a GradScaler can only be supplied with fp16 precision")
        if accumulate_grad_batches < 1:
            raise ValueError("accumulate_grad_batches must be at least one")

        self.model = model.to(self.device)
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.training_loss_fn = training_loss_fn
        self.grad_clip_norm = grad_clip_norm
        self.precision = precision
        self.scaler = scaler or (GradScaler("cuda") if precision == "fp16" else None)
        self._autocast_dtype = torch.float16 if precision == "fp16" else torch.bfloat16
        self._autocast_enabled = precision != "fp32"
        self.accumulate_grad_batches = accumulate_grad_batches

    def _optimizer_step(self, accumulated_samples: int) -> None:
        """Normalize accumulated gradients by sample count and update parameters."""

        if accumulated_samples < 1:
            raise ValueError("accumulated_samples must be greater than zero")
        if self.scaler is not None:
            self.scaler.unscale_(self.optimizer)

        for parameter in self.model.parameters():
            if parameter.grad is None:
                continue
            parameter.grad.div_(accumulated_samples)
            if self.scaler is None and not bool(torch.isfinite(parameter.grad).all()):
                self.optimizer.zero_grad(set_to_none=True)
                raise FloatingPointError("non-finite gradient encountered; optimizer step aborted")

        if self.grad_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.grad_clip_norm,
                error_if_nonfinite=self.scaler is None,
            )
        if self.scaler is not None:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()

    def _run_epoch(self, loader: DataLoader[Any], *, training: bool) -> EpochMetrics:
        self.model.train(training)
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        total_batches = 0
        supports_accuracy = True
        accumulated_samples = 0
        accumulated_batches = 0

        with torch.set_grad_enabled(training):
            for raw_batch in loader:
                batch = Batch.from_data_loader_output(raw_batch).to(self.device)
                targets = batch.targets
                batch_size = int(targets.shape[0])

                if training and accumulated_batches == 0:
                    self.optimizer.zero_grad(set_to_none=True)
                autocast_context = (
                    torch.autocast(
                        device_type=self.device.type,
                        dtype=self._autocast_dtype,
                    )
                    if self._autocast_enabled
                    else nullcontext()
                )
                with autocast_context:
                    logits = batch.call_model(self.model)
                    if not bool(torch.isfinite(logits).all()):
                        raise FloatingPointError(
                            "non-finite model output encountered; optimizer step aborted"
                        )
                    loss_function = (
                        self.training_loss_fn
                        if training and self.training_loss_fn is not None
                        else self.loss_fn
                    )
                    loss = loss_function(logits, targets)
                if loss.ndim != 0:
                    raise ValueError("loss_fn must return a scalar mean loss")
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("non-finite loss encountered; optimizer step aborted")

                if training:
                    weighted_loss = loss * batch_size
                    if self.scaler is not None:
                        torch.autograd.backward(self.scaler.scale(weighted_loss))
                    else:
                        torch.autograd.backward(weighted_loss)
                    accumulated_samples += batch_size
                    accumulated_batches += 1
                    if accumulated_batches >= self.accumulate_grad_batches:
                        self._optimizer_step(accumulated_samples)
                        accumulated_samples = 0
                        accumulated_batches = 0

                total_loss += float(loss.detach().item()) * batch_size
                total_samples += batch_size
                total_batches += 1
                if logits.ndim == 2 and targets.ndim == 1:
                    total_correct += int((logits.detach().argmax(dim=1) == targets).sum().item())
                else:
                    supports_accuracy = False

        if training and accumulated_batches > 0:
            self._optimizer_step(accumulated_samples)
        if total_samples == 0:
            raise ValueError("data loader produced no samples")
        accuracy = total_correct / total_samples if supports_accuracy else None
        return EpochMetrics(
            loss=total_loss / total_samples,
            accuracy=accuracy,
            samples=total_samples,
            batches=total_batches,
        )

    def train_epoch(self, loader: DataLoader[Any]) -> EpochMetrics:
        """Run one optimization epoch."""

        return self._run_epoch(loader, training=True)

    def evaluate(self, loader: DataLoader[Any]) -> EpochMetrics:
        """Evaluate without gradients or optimizer updates."""

        with torch.inference_mode():
            return self._run_epoch(loader, training=False)

    def fit(
        self,
        train_loader: DataLoader[Any],
        validation_loader: DataLoader[Any],
        *,
        epochs: int,
        start_epoch: int = 1,
        scheduler: LRScheduler | ReduceLROnPlateau | None = None,
        on_epoch_end: Callable[[EpochRecord], None] | None = None,
    ) -> list[EpochRecord]:
        """Train for a fixed number of epochs and optionally report each completed epoch."""

        if epochs < 1:
            raise ValueError("epochs must be at least one")
        if start_epoch < 1:
            raise ValueError("start_epoch must be at least one")

        history: list[EpochRecord] = []
        for epoch in range(start_epoch, start_epoch + epochs):
            train_metrics = self.train_epoch(train_loader)
            validation_metrics = self.evaluate(validation_loader)
            if isinstance(scheduler, ReduceLROnPlateau):
                scheduler.step(validation_metrics.loss)
            elif scheduler is not None:
                scheduler.step()
            record = EpochRecord(
                epoch=epoch,
                train=train_metrics,
                validation=validation_metrics,
                learning_rate=float(self.optimizer.param_groups[0]["lr"]),
            )
            history.append(record)
            if on_epoch_end is not None:
                on_epoch_end(record)
        return history

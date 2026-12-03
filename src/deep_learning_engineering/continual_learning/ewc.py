"""Diagonal empirical-Fisher regularization for continual learning."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from deep_learning_engineering.training.engine import Batch, BatchLike, ModelInputs

_STATE_VERSION = 1
LossFunction = Callable[[Tensor, Tensor], Tensor]


class DiagonalEWC:
    """A diagonal empirical-Fisher approximation for one previous task.

    The object stores a reference parameter snapshot and a diagonal Fisher
    estimate on CPU. Add penalty(model) to the current task's data loss.
    Multiple task constraints can be combined by summing their penalties.

    Per-sample gradients are used when estimating the empirical Fisher:
    F_i = mean_n (d log p(y_n | x_n, theta) / d theta_i)^2.
    """

    def __init__(
        self,
        *,
        strength: float,
        fisher_diagonal: Mapping[str, Tensor],
        reference_parameters: Mapping[str, Tensor],
    ) -> None:
        if not math.isfinite(strength) or strength < 0.0:
            raise ValueError("strength must be finite and non-negative")
        if not fisher_diagonal:
            raise ValueError("fisher_diagonal must not be empty")
        if set(fisher_diagonal) != set(reference_parameters):
            raise ValueError("Fisher and reference parameter names must match")

        self.strength = float(strength)
        self._fisher = {
            name: tensor.detach().to(device="cpu").clone()
            for name, tensor in fisher_diagonal.items()
        }
        self._reference = {
            name: tensor.detach().to(device="cpu").clone()
            for name, tensor in reference_parameters.items()
        }
        for name in self._fisher:
            if self._fisher[name].shape != self._reference[name].shape:
                raise ValueError(f"Fisher and reference shapes differ for parameter {name}")
            if not self._fisher[name].is_floating_point():
                raise TypeError("Fisher tensors must have a floating-point dtype")
            if not bool(torch.isfinite(self._fisher[name]).all()):
                raise ValueError("Fisher tensors must contain only finite values")
            if bool((self._fisher[name] < 0).any()):
                raise ValueError("Fisher importance values must be non-negative")

    @classmethod
    def estimate(
        cls,
        model: nn.Module,
        data_loader: DataLoader[BatchLike],
        loss_fn: LossFunction,
        *,
        strength: float = 1.0,
        device: str | torch.device | None = None,
        max_samples: int | None = None,
    ) -> DiagonalEWC:
        """Estimate diagonal empirical Fisher and snapshot current parameters.

        This implementation uses one example per gradient calculation. That is
        more expensive than squaring a batch-averaged gradient, but corresponds
        to the usual empirical-Fisher estimator more closely. max_samples bounds
        estimation cost for large datasets.
        """

        if not math.isfinite(strength) or strength < 0.0:
            raise ValueError("strength must be finite and non-negative")
        if max_samples is not None and max_samples < 1:
            raise ValueError("max_samples must be greater than zero")

        trainable_parameters = {
            name: parameter
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }
        if not trainable_parameters:
            raise ValueError("model has no trainable parameters")
        parameter_devices = {parameter.device for parameter in trainable_parameters.values()}
        if len(parameter_devices) != 1:
            raise ValueError("all trainable model parameters must be on the same device")
        model_device = next(iter(parameter_devices))
        target_device = torch.device(device) if device is not None else model_device
        if target_device != model_device:
            raise ValueError("device must match the model's current parameter device")

        parameter_names = tuple(trainable_parameters)
        parameters = tuple(trainable_parameters.values())
        reference = {
            name: parameter.detach().cpu().clone()
            for name, parameter in trainable_parameters.items()
        }
        fisher_sum = {name: torch.zeros_like(value) for name, value in reference.items()}

        previous_training_modes = [(module, module.training) for module in model.modules()]
        model.eval()
        sample_count = 0
        try:
            with torch.enable_grad():
                for raw_batch in data_loader:
                    batch = Batch.from_data_loader_output(raw_batch).to(target_device)
                    for index in range(batch.targets.shape[0]):
                        if max_samples is not None and sample_count >= max_samples:
                            break
                        sample_inputs: ModelInputs
                        if isinstance(batch.inputs, Tensor):
                            sample_inputs = batch.inputs[index : index + 1]
                        else:
                            sample_inputs = {
                                name: value[index : index + 1]
                                for name, value in batch.inputs.items()
                            }
                        sample_batch = Batch(
                            inputs=sample_inputs,
                            targets=batch.targets[index : index + 1],
                        )
                        logits = sample_batch.call_model(model)
                        sample_loss = loss_fn(logits, sample_batch.targets)
                        if sample_loss.ndim != 0:
                            raise ValueError("loss_fn must return a scalar per-sample loss")
                        if not bool(torch.isfinite(sample_loss)):
                            raise FloatingPointError("non-finite loss during Fisher estimation")

                        gradients = torch.autograd.grad(
                            sample_loss,
                            parameters,
                            allow_unused=True,
                        )
                        for name, gradient in zip(parameter_names, gradients, strict=True):
                            if gradient is not None:
                                if not bool(torch.isfinite(gradient).all()):
                                    raise FloatingPointError(
                                        "non-finite gradient during Fisher estimation"
                                    )
                                fisher_sum[name].add_(gradient.detach().cpu().square())
                        sample_count += 1
                    if max_samples is not None and sample_count >= max_samples:
                        break
        finally:
            for module, was_training in previous_training_modes:
                module.training = was_training

        if sample_count == 0:
            raise ValueError("Fisher estimation data loader produced no samples")
        fisher = {name: importance.div(sample_count) for name, importance in fisher_sum.items()}
        return cls(
            strength=strength,
            fisher_diagonal=fisher,
            reference_parameters=reference,
        )

    def penalty(self, model: nn.Module) -> Tensor:
        """Return the scalar quadratic EWC penalty on current model parameters."""

        current_parameters = dict(model.named_parameters())
        missing = set(self._reference).difference(current_parameters)
        if missing:
            raise ValueError(f"model is missing EWC parameters: {sorted(missing)}")

        penalty: Tensor | None = None
        for name, reference in self._reference.items():
            parameter = current_parameters[name]
            if parameter.shape != reference.shape:
                raise ValueError(f"parameter shape changed for EWC parameter {name}")
            importance = self._fisher[name].to(device=parameter.device, dtype=parameter.dtype)
            reference_value = reference.to(device=parameter.device, dtype=parameter.dtype)
            term = (importance * (parameter - reference_value).square()).sum()
            penalty = term if penalty is None else penalty + term

        if penalty is None:
            raise RuntimeError("EWC state contains no parameters")
        return penalty * (0.5 * self.strength)

    def state_dict(self) -> dict[str, Any]:
        """Return EWC state that can be stored in a restricted PyTorch checkpoint."""

        return {
            "state_version": _STATE_VERSION,
            "strength": self.strength,
            "fisher_diagonal": {name: value.clone() for name, value in self._fisher.items()},
            "reference_parameters": {
                name: value.clone() for name, value in self._reference.items()
            },
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> DiagonalEWC:
        """Restore EWC state created by state_dict."""

        if state.get("state_version") != _STATE_VERSION:
            raise ValueError("unsupported EWC state version")
        return cls(
            strength=float(state["strength"]),
            fisher_diagonal=state["fisher_diagonal"],
            reference_parameters=state["reference_parameters"],
        )

"""PyTorch model construction and invocation for the shared LTN API."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any
from warnings import warn

import torch
from torch import nn


def validate_model(model: object) -> None:
    """Reject models from the other backend before tensor conversion."""
    if any(cls.__module__.startswith(("tensorflow.", "keras.")) for cls in type(model).__mro__):
        raise TypeError("A TensorFlow/Keras model cannot be used with the PyTorch backend.")
    if not callable(model):
        raise TypeError("An LTN model must be callable.")


def call_model(model: Callable, inputs: Any, *args: Any, **kwargs: Any) -> Any:
    """Apply an explicit training mode temporarily, preserving every submodule's prior mode."""
    training = kwargs.pop("training", None)
    if not isinstance(model, nn.Module) or training is None:
        return model(inputs, *args, **kwargs)
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.train(bool(training))
        return model(inputs, *args, **kwargs)
    finally:
        for module, previous in modes:
            module.training = previous


def trainable_variables(model: object) -> list[torch.Tensor]:
    """Return native trainable parameters, including lazy uninitialized parameters."""
    if not isinstance(model, nn.Module):
        return []
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def _as_shape(shape: int | list[int] | tuple[int, ...]) -> tuple[int, ...]:
    return tuple(shape) if isinstance(shape, (list, tuple)) else (shape,)


def _select_classes(values: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    indices = indices.to(dtype=torch.long, device=values.device)
    if indices.ndim != 2 or indices.shape[0] != values.shape[0]:
        raise ValueError("Class indices must provide one index tuple per individual.")
    if indices.shape[1] >= values.ndim:
        raise ValueError("Class index tuples exceed the logits dimensions.")
    # Torch advanced indexing otherwise accepts negative labels as classes from the end.
    for axis, column in enumerate(indices.unbind(dim=1), start=1):
        if torch.any((column < 0) | (column >= values.shape[axis])):
            raise IndexError(f"Class indices must be in [0, {values.shape[axis]}).")
    batches = torch.arange(values.shape[0], device=values.device)
    return values[(batches, *indices.unbind(dim=1))]


class MLP(nn.Module):
    """An MLP over flattened inputs, with a predicate or shaped function output."""

    def __init__(
        self,
        input_shapes: Sequence[int | list[int] | tuple[int, ...]],
        output_shape: int | list[int] | tuple[int, ...] | None = None,
        hidden_layer_sizes: Sequence[int] = (16, 16),
    ) -> None:
        super().__init__()
        self.input_shapes = [_as_shape(shape) for shape in input_shapes]
        self.output_shape = None if output_shape is None else _as_shape(output_shape)
        layers = []
        size = sum(math.prod(shape) for shape in self.input_shapes)
        for units in hidden_layer_sizes:
            layers.extend((nn.Linear(size, units), nn.ELU()))
            size = units
        layers.append(
            nn.Linear(size, 1 if self.output_shape is None else math.prod(self.output_shape))
        )
        if self.output_shape is None:
            layers.append(nn.Sigmoid())
        self.layers = nn.Sequential(*layers)

    def forward(self, inputs: torch.Tensor | list[torch.Tensor]) -> torch.Tensor:
        values = list(inputs) if isinstance(inputs, (list, tuple)) else [inputs]
        if len(values) != len(self.input_shapes):
            raise ValueError(f"The MLP expects {len(self.input_shapes)} inputs, got {len(values)}.")
        for value, shape in zip(values, self.input_shapes, strict=True):
            if tuple(value.shape[1:]) != shape:
                raise ValueError(
                    f"The MLP expects feature shape {shape}, got {tuple(value.shape[1:])}."
                )
        flattened = [
            value.reshape(value.shape[0], math.prod(shape))
            for value, shape in zip(values, self.input_shapes, strict=True)
        ]
        joined = torch.cat(flattened, dim=1) if len(flattened) > 1 else flattened[0]
        result = self.layers(joined)
        return (
            result
            if self.output_shape is None
            else result.reshape(result.shape[0], *self.output_shape)
        )


class LambdaModel(nn.Module):
    """Wrap a differentiable tensor callable as a native PyTorch module."""

    def __init__(self, lambda_operator: Callable) -> None:
        super().__init__()
        self.operator = lambda_operator

    def forward(self, inputs: Any) -> torch.Tensor:
        return self.operator(inputs)


class FromLogitsModel(nn.Module):
    """Transform a list-input logits model and optionally select one class per individual."""

    def __init__(
        self, logits_model: Callable, activation: Callable, with_class_indexing: bool
    ) -> None:
        super().__init__()
        validate_model(logits_model)
        self.logits_model = logits_model
        self.activation = activation
        self.with_class_indexing = with_class_indexing

    def forward(
        self,
        inputs: list[torch.Tensor],
        *args: Any,
        training: bool | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        logits_inputs = inputs[:-1] if self.with_class_indexing else inputs
        logits = call_model(self.logits_model, logits_inputs, *args, training=training, **kwargs)
        truth_degrees = self.activation(logits)
        if not self.with_class_indexing:
            return truth_degrees
        return _select_classes(truth_degrees, inputs[-1])


class SigmoidModel(FromLogitsModel):
    """Apply sigmoid to a native logits model, optionally indexing classes."""

    def __init__(
        self, logits_model: Callable, with_class_indexing: bool = False, **kwargs: Any
    ) -> None:
        super().__init__(logits_model, torch.sigmoid, with_class_indexing)


class SoftmaxModel(FromLogitsModel):
    """Apply softmax and index a class for each individual."""

    def __init__(self, logits_model: Callable, **kwargs: Any) -> None:
        super().__init__(logits_model, lambda values: torch.softmax(values, dim=-1), True)


class LogitsToPredicateModel(nn.Module):
    """Compatibility wrapper for the deprecated tensor-input logits model API."""

    def __init__(self, logits_model: Callable, single_label: bool = True) -> None:
        warn(
            "`LogitsToPredicateModel` is deprecated. Use `ltn.Predicate.FromLogits` instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__()
        validate_model(logits_model)
        self.logits_model = logits_model
        self.to_probs = (
            (lambda values: torch.softmax(values, dim=-1)) if single_label else torch.sigmoid
        )

    def forward(self, inputs: list[torch.Tensor]) -> torch.Tensor:
        probabilities = self.to_probs(self.logits_model(inputs[0]))
        return _select_classes(probabilities, torch.stack(inputs[1:], dim=1))

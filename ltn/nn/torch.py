"""PyTorch model construction and invocation for the shared LTN API."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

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


def check_class_index_source(valid: Any) -> None:
    """Reject labels that lost their original type or precision in float32."""
    if not valid:
        raise ValueError("Class indices must be finite integers.")


class FromLogitsModel(nn.Module):
    """Apply an activation to the logits of a model, optionally selecting one class each."""

    def __init__(
        self,
        logits_model: Callable,
        activation: Callable,
        with_class_indexing: bool,
        name: str | None = None,
    ) -> None:
        """`name` is accepted for parity with the Keras wrapper, which needs one."""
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
        if self.with_class_indexing:
            from ltn.nn import class_index

            indices = class_index(inputs)
            if not isinstance(indices, torch.Tensor):
                raise ValueError("Class indices must be an integer-valued tensor.")
            if indices.ndim != 2 or indices.shape[-1] == 0:
                raise ValueError("Class indices must contain at least one index per individual.")
            if indices.is_complex() or indices.dtype == torch.bool:
                raise ValueError("Class indices must be finite integers.")
            if indices.is_floating_point() and torch.any(
                ~torch.isfinite(indices) | (indices != torch.round(indices))
            ):
                raise ValueError("Class indices must be finite integers.")
        logits_inputs = inputs[:-1] if self.with_class_indexing else inputs
        # like other models: a list only for several inputs
        if isinstance(logits_inputs, (list, tuple)) and len(logits_inputs) == 1:
            logits_inputs = logits_inputs[0]
        logits = call_model(self.logits_model, logits_inputs, *args, training=training, **kwargs)
        truth_degrees = self.activation(logits)
        if not self.with_class_indexing:
            return truth_degrees
        return _select_classes(truth_degrees, inputs[-1])

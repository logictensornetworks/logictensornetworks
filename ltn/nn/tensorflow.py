"""TensorFlow/Keras model construction and invocation for the shared LTN API."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers


def _as_shape(shape: int | list[int] | tuple[int, ...]) -> tuple[int, ...]:
    return tuple(shape) if isinstance(shape, (list, tuple)) else (shape,)


def MLP(
    input_shapes: Sequence[int | list[int] | tuple[int, ...]],
    output_shape: int | list[int] | tuple[int, ...] | None = None,
    hidden_layer_sizes: Sequence[int] = (16, 16),
) -> tf.keras.Model:
    """Build a predicate MLP, or a function MLP when output_shape is supplied."""
    inputs = [tf.keras.Input(_as_shape(shape)) for shape in input_shapes]
    flat_inputs = [layers.Flatten()(x) for x in inputs]
    hidden = layers.Concatenate()(flat_inputs) if len(flat_inputs) > 1 else flat_inputs[0]
    for units in hidden_layer_sizes:
        hidden = layers.Dense(units, activation=tf.nn.elu)(hidden)
    if output_shape is None:
        outputs = layers.Dense(1, activation=tf.nn.sigmoid)(hidden)
    else:
        output_shape = _as_shape(output_shape)
        flat_outputs = layers.Dense(int(np.prod(output_shape)))(hidden)
        outputs = layers.Reshape(output_shape)(flat_outputs)
    return tf.keras.Model(inputs=inputs, outputs=outputs)


def call_model(model: Callable, inputs: Any, *args: Any, **kwargs: Any) -> Any:
    """Preserve Keras call arguments and enclosing training context."""
    return model(inputs, *args, **kwargs)


def validate_model(model: object) -> None:
    """Reject a model from the other backend before tensor conversion."""
    if any(cls.__module__.startswith("torch.") for cls in type(model).__mro__):
        raise TypeError("A PyTorch model cannot be used with the TensorFlow backend.")
    if not callable(model):
        raise TypeError("An LTN model must be callable.")


def trainable_variables(model: object) -> list[Any]:
    """Read initialized trainable weights, including a partly built Keras 2 composite."""
    if not getattr(model, "trainable", True):
        return []
    try:
        return list(getattr(model, "trainable_variables", []))
    except ValueError as error:
        if not (
            hasattr(model, "_trainable_weights")
            and str(error).startswith("Weights for model ")
            and "have not yet been created" in str(error)
        ):
            raise
    params = list(model._trainable_weights)
    for layer in model._flatten_modules(include_self=False, recursive=False):
        params += trainable_variables(layer)
    return params


class LambdaModel(tf.keras.Model):
    """Simple `tf.keras.Model` that implements a lambda layer."""

    def __init__(self, lambda_operator: Callable) -> None:
        super().__init__()
        self.lambda_layer = layers.Lambda(lambda_operator)

    def call(self, inputs: tf.Tensor | list[tf.Tensor]) -> tf.Tensor:
        return self.lambda_layer(inputs)


def check_class_index_source(valid: Any) -> None:
    """Reject labels that lost their original type or precision in float32."""
    if valid is False:
        raise ValueError("Class indices must be finite integers.")
    tf.debugging.assert_equal(valid, True, message="Class indices must be finite integers.")


class FromLogitsModel(tf.keras.Model):
    """Keras logits wrapper preserving arguments, training context and weight ownership."""

    def __init__(
        self,
        logits_model: tf.keras.Model,
        activation: Callable,
        with_class_indexing: bool,
        name: str,
    ) -> None:
        # Explicit names avoid the leading underscores Keras 3 derives from
        # private class names, which are invalid root scopes in tf.function.
        # Keras must not round a fractional label to an integer before validation.
        super().__init__(name=name, autocast=not with_class_indexing)
        self.logits_model = logits_model
        self.activation = activation
        self.with_class_indexing = with_class_indexing

    def __call__(self, inputs, *args, **kwargs):
        # Keep the public calling convention, but give Keras a non-variadic
        # call signature. Its automatic build trace otherwise replays *args
        # and **kwargs as literal keywords instead of unpacking them.
        if "_ltn_args" in kwargs and "_ltn_kwargs" in kwargs:
            # Functional models replay the already-packed Keras node inputs.
            return super().__call__(inputs, *args, **kwargs)
        context_kwargs = {}
        if "training" in kwargs:
            context_kwargs["training"] = kwargs.pop("training")
        # Omission must stay omission: passing training=None here would clear
        # an enclosing model's training context in Keras 3.
        return super().__call__(inputs, _ltn_args=args, _ltn_kwargs=kwargs, **context_kwargs)

    def call(self, inputs, _ltn_args=(), _ltn_kwargs=None, training=None):
        if self.with_class_indexing:
            from ltn.nn import class_index

            indices = class_index(inputs)
            tf.debugging.assert_rank(indices, 2, message="Class indices must have rank two.")
            tf.debugging.assert_positive(
                tf.shape(indices)[-1],
                message="Class indices must contain at least one index per individual.",
            )
            if indices.dtype.is_floating:
                message = "Class indices must be finite integers."
                indices = tf.debugging.assert_all_finite(indices, message)
                tf.debugging.assert_equal(indices, tf.round(indices), message=message)
            elif not indices.dtype.is_integer:
                raise ValueError("Class indices must be finite integers.")
            indices = tf.cast(indices, tf.int64)
        logits_inputs = inputs[:-1] if self.with_class_indexing else inputs
        # like other Keras models: a list only for several inputs
        if isinstance(logits_inputs, (list, tuple)) and len(logits_inputs) == 1:
            logits_inputs = logits_inputs[0]
        model_kwargs = dict(_ltn_kwargs or {})
        if training is not None:
            model_kwargs["training"] = training
        logits = self.logits_model(logits_inputs, *_ltn_args, **model_kwargs)
        truth_degrees = self.activation(logits)
        if self.with_class_indexing:
            # gather_nd alone can return zeros for out-of-bounds indices on a GPU.
            limits = tf.shape(truth_degrees, out_type=tf.int64)[1 : 1 + tf.shape(indices)[-1]]
            tf.debugging.assert_non_negative(indices, message="Class indices must be nonnegative.")
            tf.debugging.assert_less(indices, limits, message="Class indices out of bounds.")
            return tf.gather_nd(truth_degrees, indices, batch_dims=1)
        return truth_degrees

    @property
    def trainable_variables(self) -> list[tf.Variable]:
        return self.logits_model.trainable_variables

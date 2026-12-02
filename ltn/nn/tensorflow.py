"""TensorFlow/Keras model construction and invocation for the shared LTN API."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any
from warnings import warn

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
        super().__init__(name=name)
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
        logits_inputs = inputs[:-1] if self.with_class_indexing else inputs
        model_kwargs = dict(_ltn_kwargs or {})
        if training is not None:
            model_kwargs["training"] = training
        logits = self.logits_model(logits_inputs, *_ltn_args, **model_kwargs)
        truth_degrees = self.activation(logits)
        if self.with_class_indexing:
            indices = tf.cast(inputs[-1], tf.int32)
            return tf.gather_nd(truth_degrees, indices, batch_dims=1)
        return truth_degrees

    @property
    def trainable_variables(self) -> list[tf.Variable]:
        return self.logits_model.trainable_variables


class SigmoidModel(FromLogitsModel):
    def __init__(
        self, logits_model: tf.keras.Model, with_class_indexing: bool = False, **kwargs: Any
    ) -> None:
        """logits_model must accept a list of inputs; the final input optionally indexes classes."""
        super().__init__(
            logits_model, tf.math.sigmoid, with_class_indexing, name="sigmoid_tf_model"
        )


class SoftmaxModel(FromLogitsModel):
    def __init__(self, logits_model: tf.keras.Model, **kwargs: Any) -> None:
        """logits_model: Must have last axis for classes, even if only one class."""
        super().__init__(logits_model, tf.nn.softmax, True, name="softmax_tf_model")


class LogitsToPredicateModel(tf.keras.Model):
    """Compatibility wrapper for the deprecated tensor-input logits model API."""

    def __init__(self, logits_model: tf.keras.Model, single_label: bool = True) -> None:
        warn(
            "`LogitsToPredicateModel` is deprecated. Use `ltn.Predicate.FromLogits` instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__()
        self.logits_model = logits_model
        self.to_probs = tf.nn.softmax if single_label else tf.math.sigmoid

    def call(self, inputs: list[tf.Tensor]) -> tf.Tensor:
        logits = self.logits_model(inputs[0])
        probabilities = self.to_probs(logits)
        indices = tf.cast(tf.stack(inputs[1:], axis=1), tf.int32)
        return tf.gather_nd(probabilities, indices, batch_dims=1)

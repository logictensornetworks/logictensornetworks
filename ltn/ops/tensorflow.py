"""TensorFlow tensor operations, preserving its native graph and gradient behavior."""

import builtins
import warnings
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import tensorflow as tf

Tensor = tf.Tensor
float32, int32, int64, bool = tf.float32, tf.int32, tf.int64, tf.bool
newaxis = None
shape_error = (tf.errors.InvalidArgumentError,)

shape = tf.shape
rank = tf.rank
reshape = tf.reshape
concat = tf.concat
stack = tf.stack
gather = tf.gather
gather_nd = tf.gather_nd
expand_dims = tf.expand_dims
repeat = tf.repeat
transpose = tf.transpose
broadcast_to = tf.broadcast_to
reduce_any = tf.reduce_any
reduce_all = tf.reduce_all
reduce_sum = tf.reduce_sum
reduce_min = tf.reduce_min
reduce_max = tf.reduce_max
reduce_mean = tf.reduce_mean
reduce_prod = tf.reduce_prod
where = tf.where
equal = tf.equal
less_equal = tf.less_equal
minimum = tf.minimum
maximum = tf.maximum
multiply = tf.multiply
divide = tf.divide
divide_no_nan = tf.math.divide_no_nan
pow = tf.pow
log = tf.math.log
log1p = tf.math.log1p
expm1 = tf.math.expm1
log_sigmoid = tf.math.log_sigmoid
log_softmax = tf.nn.log_softmax
reduce_logsumexp = tf.reduce_logsumexp
is_finite = tf.math.is_finite
squeeze = tf.squeeze
exp = tf.exp
square = tf.square
sqrt = tf.sqrt
ones_like = tf.ones_like
zeros_like = tf.zeros_like
ones = tf.ones
zeros = tf.zeros
range = tf.range
logical_not = tf.logical_not
logical_and = tf.logical_and
eye = tf.eye
random_uniform = tf.random.uniform
clip_by_value = tf.clip_by_value
sigmoid = tf.math.sigmoid
softmax = tf.nn.softmax
argmax = tf.argmax
elu = tf.nn.elu
stop_gradient = tf.stop_gradient
is_tensor = tf.is_tensor


def check_tensor_backend(value: Any) -> None:
    """Reject foreign tensors rather than silently detaching them through NumPy."""
    if any(cls.__module__.startswith("torch") for cls in type(value).__mro__):
        raise TypeError("A PyTorch tensor cannot be used with the TensorFlow LTN backend.")
    if isinstance(value, (list, tuple)):
        for item in value:
            check_tensor_backend(item)


def cast(value: Any, dtype: tf.dtypes.DType | str) -> tf.Tensor | tf.RaggedTensor:
    """Cast without accepting tensors owned by another framework."""
    check_tensor_backend(value)
    return tf.cast(value, dtype)


def constant(value: Any, dtype: tf.dtypes.DType | str | None = None) -> tf.Tensor:
    """Construct a native constant without converting another framework's tensor."""
    check_tensor_backend(value)
    if isinstance(value, tf.Variable):
        # Match the detached eager snapshot without calling Variable.numpy() during tracing.
        snapshot = tf.stop_gradient(value)
        return snapshot if dtype is None else tf.cast(snapshot, dtype)
    return tf.constant(value, dtype=dtype)


def convert_to_tensor(value: Any, dtype: tf.dtypes.DType | str | None = None) -> tf.Tensor:
    """Convert data while retaining TensorFlow gradients."""
    check_tensor_backend(value)
    return tf.convert_to_tensor(value, dtype=dtype)


def variable(
    value: Any,
    trainable: builtins.bool = True,
    constraint: Callable[[tf.Tensor], tf.Tensor] | None = None,
    dtype: tf.dtypes.DType | str | None = None,
) -> tf.Variable:
    """Create a native trainable value, with an optional optimizer constraint."""
    check_tensor_backend(value)
    return tf.Variable(value, trainable=trainable, constraint=constraint, dtype=dtype)


def ndim(value: Any) -> int | None:
    """Return the statically known tensor rank."""
    if isinstance(value, tf.Variable):
        return value.shape.rank  # Converting a variable adds a graph read just to get its rank.
    return tf.convert_to_tensor(value).shape.rank


def ensure_dynamic_features(value: tf.Tensor, n_free: int) -> tf.Tensor:
    """Give scalar individuals one feature axis when the input rank is unknown."""
    if n_free:
        tf.debugging.assert_rank_at_least(value, 1, message="LTN Variables need a domain axis.")
    return tf.cond(tf.rank(value) == n_free, lambda: tf.expand_dims(value, -1), lambda: value)


def is_trainable(value: Any) -> builtins.bool:
    """Whether a native value is marked trainable."""
    return getattr(value, "trainable", False)


def to_numpy(value: tf.Tensor | tf.Variable) -> np.ndarray | np.generic:
    """Read an eager value as a NumPy array."""
    return value.numpy()


def to_scalar(value: Any) -> float:
    """Read an eager scalar value."""
    return float(value)


def check_gradient_context(tape: tf.GradientTape | None) -> None:
    """Preserve the TensorFlow tape check for variables built from constants."""
    if tape is None:
        warnings.warn(
            f"No instance of {tf.GradientTape} passed in argument when creating a LTN variable "
            "from constants. LTN cannot verify that a tape is recording. If you created the "
            "variable within the scope of a tape, or that you don't need to track weights "
            "(e.g. non-trainable constants), you can ignore this warning.",
            stacklevel=3,
        )
    elif not tape._recording:
        raise ValueError("The tape is not recording.")


def masked_aggregate(
    aggregator: Callable[..., tf.Tensor | tf.RaggedTensor],
    values: tf.Tensor,
    mask: tf.Tensor,
    axis: int | Sequence[int] | tf.Tensor,
    **kwargs: Any,
) -> tf.Tensor:
    """Apply a custom aggregator to selected values using TensorFlow's ragged rows."""
    axes = [axis] if isinstance(axis, int) else list(axis)
    axes = [a % len(values.shape) for a in axes]
    remaining = [a for a in builtins.range(len(values.shape)) if a not in axes]
    dimensions = tf.shape(values)
    # an explicit dtype: an empty list (every axis aggregated) would otherwise become float32
    output_shape = tf.gather(dimensions, tf.constant(remaining, dtype=tf.int32))
    ordered = tf.transpose(values, remaining + axes)
    ordered_mask = tf.transpose(tf.broadcast_to(mask, dimensions), remaining + axes)
    rows = tf.reduce_prod(output_shape)
    columns = tf.reduce_prod(tf.gather(dimensions, tf.constant(axes, dtype=tf.int32)))
    selected = tf.ragged.boolean_mask(
        tf.reshape(ordered, [rows, columns]), tf.reshape(ordered_mask, [rows, columns])
    )
    keepdims = kwargs.pop("keepdims", False)
    result = aggregator(selected, axis=1, **kwargs)
    if isinstance(result, tf.RaggedTensor):
        result = result.to_tensor()
    if keepdims:
        output_shape = tf.stack(
            [1 if a in axes else dimensions[a] for a in builtins.range(len(values.shape))]
        )
    return tf.reshape(result, output_shape)


def check_feature_emptiness(u: tf.Tensor, v: tf.Tensor) -> None:
    """Prevent broadcasting a nonempty feature to zero elements."""
    message = "Cannot broadcast empty and nonempty features together."
    left, right = u.shape[1:], v.shape[1:]
    if left.is_fully_defined() and right.is_fully_defined():
        if (0 in left) != (0 in right):
            raise ValueError(message)
        return
    tf.debugging.assert_equal(
        tf.reduce_any(tf.shape(u)[1:] == 0),
        tf.reduce_any(tf.shape(v)[1:] == 0),
        message=message,
    )


def select_classes(values: tf.Tensor, indices: Any, batch_dims: int) -> tf.Tensor:
    """values[b..., indices[b..., e...]]: one class per index, without copying the classes.

    `values` has `batch_dims` axes, then a class axis; `indices` starts with the same axes.
    """
    indices = tf.cast(indices, tf.float32)
    n_classes = tf.cast(tf.shape(values)[batch_dims], tf.float32)
    tf.debugging.assert_equal(indices, tf.round(indices), message="Class indices must be integers.")
    tf.debugging.assert_greater_equal(indices, 0.0, message="Class indices must be >= 0.")
    tf.debugging.assert_less(indices, n_classes, message="Class indices must be < n_classes.")
    indices = tf.cast(indices, tf.int32)
    return tf.gather(values, indices, axis=batch_dims, batch_dims=batch_dims)

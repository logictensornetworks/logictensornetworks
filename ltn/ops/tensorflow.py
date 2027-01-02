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
cond = tf.cond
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
    return tf.convert_to_tensor(value).shape.rank


def is_trainable(value: Any) -> builtins.bool:
    """Whether a native value is marked trainable."""
    return getattr(value, "trainable", False)


def align_mask_devices(body: Any, mask: Any) -> tuple[Any, Any]:
    """Leave mask placement to TensorFlow."""
    return body, mask


def align_scalar_devices(values: Sequence[Any]) -> list[Any]:
    """Leave logical operand placement to TensorFlow's native device handling."""
    return list(values)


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
    dimensions = tf.shape(values)
    rank = values.shape.rank
    if rank is None:
        # A traced formula can have trailing axes unknown at trace time.
        rank = tf.rank(values)
        indices = tf.range(rank)
        reduced = tf.constant(axes, dtype=tf.int32) % rank
        keep = tf.reduce_all(indices[:, None] != reduced, axis=1)
        remaining = tf.boolean_mask(indices, keep)
        order = tf.concat([remaining, reduced], axis=0)
    else:
        axes = [a % rank for a in axes]
        kept = [a for a in builtins.range(rank) if a not in axes]
        remaining = tf.constant(kept, dtype=tf.int32)
        reduced = tf.constant(axes, dtype=tf.int32)
        order = kept + axes
        keep = tf.constant([a not in axes for a in builtins.range(rank)], dtype=tf.bool)
    output_shape = tf.gather(dimensions, remaining)
    ordered = tf.transpose(values, order)
    ordered_mask = tf.transpose(tf.broadcast_to(mask, dimensions), order)
    rows = tf.reduce_prod(output_shape)
    columns = tf.reduce_prod(tf.gather(dimensions, reduced))
    selected = tf.ragged.boolean_mask(
        tf.reshape(ordered, [rows, columns]), tf.reshape(ordered_mask, [rows, columns])
    )
    keepdims = kwargs.pop("keepdims", False)
    result = aggregator(selected, axis=1, **kwargs)
    if isinstance(result, tf.RaggedTensor):
        result = result.to_tensor()
    if keepdims:
        output_shape = tf.where(keep, dimensions, 1)
    return tf.reshape(result, output_shape)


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

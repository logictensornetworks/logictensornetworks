from typing import Any

import ltn
from ltn import ops


def Pred_equal_strict():
    """Returns a 2-ary LTN predicate that returns 1.0 if the inputs are equal, 0.0 otherwise."""
    # The equality is measured on the list of tensors unpacked on dimension 0.
    # The model will return n truth values, where n is the number of values on dimension 0
    # (the batch dimension).
    return ltn.Predicate.Lambda(
        lambda args: ops.cast(
            ops.reduce_all(ops.equal(args[0], args[1]), axis=ops.range(1, ops.rank(args[0]))),
            dtype=ops.float32,
        )
    )


def _align_features(x: Any, other: Any) -> Any:
    """Pad after the batch axis so broadcasting never mixes individuals."""
    rank, other_rank = ops.ndim(x), ops.ndim(other)
    if rank is None or other_rank is None:
        # A compiled TensorFlow model can receive inputs of different ranks on each call.
        shape = ops.shape(x)
        missing = ops.maximum(ops.rank(other) - ops.rank(x), 0)
        padding = ops.ones([missing], dtype=ops.int32)
        return ops.reshape(x, ops.concat([shape[:1], padding, shape[1:]], axis=0))
    for _ in range(other_rank - rank):
        x = ops.expand_dims(x, axis=1)
    return x


def _squared_euclidean_distance(u: Any, v: Any) -> Any:
    """Return one squared distance per pair, reducing over all feature axes."""
    difference = _align_features(u, v) - _align_features(v, u)
    return ops.reduce_sum(ops.square(difference), axis=ops.range(1, ops.rank(difference)))


def _euclidean_distance(u: Any, v: Any) -> Any:
    """Return the distance with a zero gradient at equality, preserving NaN inputs."""
    squared = _squared_euclidean_distance(u, v)
    non_zero = squared != 0.0
    # the sqrt gradient is infinite at 0; feed it a dummy value there so that ops.where does not
    # propagate NaNs
    return ops.where(non_zero, ops.sqrt(ops.where(non_zero, squared, 1.0)), 0.0)


def Pred_equal_smooth_exp(alpha=1):
    """
    Returns a 2-ary LTN predicate. It returns exp(-alpha*d(u,v)), where d(u,v) is the
    Euclidean distance between u and v.
    NOTE: this has zero gradient when u and v are strictly equal.
    """
    return ltn.Predicate.Lambda(
        lambda args: ops.exp(-alpha * _euclidean_distance(args[0], args[1]))
    )


def Pred_equal_smooth_inv(alpha=1):
    """
    Returns a 2-ary LTN predicate. It returns 1/(1+alpha*d(u,v)), where d(u,v) is the
    Euclidean distance between u and v.
    NOTE: this has zero gradient when u and v are strictly equal.
    """
    return ltn.Predicate.Lambda(
        lambda args: 1 / (1 + alpha * _euclidean_distance(args[0], args[1]))
    )


def Func_add():
    """Returns a 2-ary LTN function that returns the element-wise addition of the inputs."""
    return ltn.Function.Lambda(lambda args: args[0] + args[1])

from __future__ import annotations

from typing import Any

import ltn
from ltn import ops


def _feature_axes(x: Any) -> Any:
    # A tensor of axes would require reading data while exporting a Torch graph.
    rank = ops.ndim(x)
    return tuple(range(1, rank)) if rank is not None else ops.range(1, ops.rank(x))


def Pred_equal_strict() -> ltn.Predicate:
    """Return 1 if all broadcast features match exactly for a pair of individuals, else 0."""

    def compare(args: list[Any]) -> Any:
        u, v = _align_features(args[0], args[1])
        matches = ops.equal(u, v)
        return ops.cast(ops.reduce_all(matches, axis=_feature_axes(matches)), ops.float32)

    return ltn.Predicate.Lambda(compare)


def _pad_features(x: Any, other: Any) -> Any:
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


def _align_features(u: Any, v: Any) -> tuple[Any, Any]:
    """Align the feature ranks without erasing a nonempty feature by broadcasting."""
    ops.check_feature_emptiness(u, v)
    return _pad_features(u, v), _pad_features(v, u)


def _squared_euclidean_distance(u: Any, v: Any) -> Any:
    """Return one squared distance per pair, reducing over all feature axes."""
    u, v = _align_features(u, v)
    difference = u - v
    return ops.reduce_sum(ops.square(difference), axis=_feature_axes(difference))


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


def Func_add() -> ltn.Function:
    """Add the broadcast features of each pair of individuals element by element."""

    def add(args: list[Any]) -> Any:
        u, v = args[0], args[1]
        return _pad_features(u, v) + _pad_features(v, u)

    return ltn.Function.Lambda(add)

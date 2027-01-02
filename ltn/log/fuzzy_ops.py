"""Fuzzy operators in the logarithm space, for log-LTN.

They take and return log truth degrees, in (-inf, 0]. See Badreddine et al., "logLTN:
Differentiable Fuzzy Logic in the Logarithm Space" (https://arxiv.org/abs/2306.14546).
"""

import math
from decimal import Decimal
from numbers import Real
from typing import Any

import numpy as np

from ltn import fuzzy_ops, ops


class Not_Std:
    """Standard negation in log space: log(1 - x), from log(x).

    Prefer formulas in negation normal form, with `Predicate.nlog`: it computes the negation of a
    predicate from its logits, exactly. `Not_Std` is for negating a formula that is not an atom,
    which loses precision when the formula is nearly true. With `stable=True`, as in
    `ltn.fuzzy_ops`, the truth degree is first scaled by (1 - eps), so the result stays finite.
    """

    def __init__(self, stable=True):
        self.stable = stable

    @fuzzy_ops._check_backend
    def __call__(self, x, stable=None):
        stable = self.stable if stable is None else stable
        if stable:
            x = x + np.log1p(-fuzzy_ops.eps)  # log((1 - eps) * exp(x))
        return log1mexp(x)


class And_Sum:
    """Product t-norm in log space: log(xy) = log(x) + log(y)."""

    @fuzzy_ops._check_backend
    def __call__(self, x, y):
        return x + y


class Or_Max:
    """Maximum t-conorm in log space: log(max(x, y)) = max(log(x), log(y))."""

    @fuzzy_ops._check_backend
    def __call__(self, x, y):
        return ops.maximum(x, y)


def _checked_alpha(alpha: Any, xs: Any = None) -> Any:
    """Validate the scale before dividing by it, including in traced calls."""
    message = "`alpha` must be a finite non-zero real scalar."
    if isinstance(alpha, np.ndarray) and alpha.ndim == 0:
        alpha = alpha.item()
    if isinstance(alpha, (bool, np.bool_)):
        raise ValueError(message)
    if isinstance(alpha, (Real, Decimal)):
        try:
            alpha = float(alpha)
        except (OverflowError, ValueError) as error:
            raise ValueError(message) from error
        if not math.isfinite(alpha) or alpha == 0:
            raise ValueError(message)
        # Common scales are representable even in float16. Check more extreme
        # scales after conversion so a nonzero Python value cannot become zero.
        half = np.finfo(np.float16)
        if xs is not None and not float(half.tiny) <= abs(alpha) <= float(half.max):
            ops.checked_exponent(ops.constant(alpha, dtype=xs.dtype), xs.dtype, message)
        return alpha
    return ops.checked_exponent(alpha, getattr(xs, "dtype", None), message)


class Or_LogMeanExp:
    """Smooth maximum for positive `alpha` and smooth minimum for negative `alpha`."""

    def __init__(self, alpha=1.0):
        _checked_alpha(alpha)
        self.alpha = alpha

    @fuzzy_ops._check_backend
    def __call__(self, x, y, alpha=None):
        xs = ops.stack([x, y], axis=-1)
        alpha = _checked_alpha(self.alpha if alpha is None else alpha, xs)
        return _log_mean_exp(xs, -1, False, alpha)


class Aggreg_Max:
    """Existential quantification with the maximum aggregator, in log space."""

    @fuzzy_ops._check_backend
    def __call__(self, xs, axis=None, keepdims=False):
        return ops.reduce_max(xs, axis=axis, keepdims=keepdims)


class Aggreg_Sum:
    """Universal quantification with the product aggregator, in log space."""

    @fuzzy_ops._check_backend
    def __call__(self, xs, axis=None, keepdims=False):
        return ops.reduce_sum(xs, axis=axis, keepdims=keepdims)


class Aggreg_Mean:
    """Universal quantification with the mean of log truth degrees (a geometric mean).

    Unlike `Aggreg_Sum`, it does not depend on the batch size, so that formulas quantified over
    domains of different sizes weigh the same in the loss ("batch-size invariance" in the paper).
    """

    @fuzzy_ops._check_backend
    def __call__(self, xs, axis=None, keepdims=False):
        return ops.reduce_mean(xs, axis=axis, keepdims=keepdims)


class Aggreg_LogMeanExp:
    """Existential quantification with a smooth maximum, bounded above by the maximum.

    For positive `alpha` the result lies in [max(xs) - log(n)/alpha, max(xs)].
    Negative `alpha` gives a smooth minimum. The scale must be finite and nonzero.
    """

    def __init__(self, alpha=1.0):
        _checked_alpha(alpha)
        self.alpha = alpha

    @fuzzy_ops._check_backend
    def __call__(self, xs, axis=None, keepdims=False, alpha=None):
        if not ops.is_tensor(xs):  # Leave TensorFlow ragged tensors intact.
            xs = ops.convert_to_tensor(xs)
        alpha = _checked_alpha(self.alpha if alpha is None else alpha, xs)
        return _log_mean_exp(xs, axis, keepdims, alpha)


def log_mean_exp(xs, axis=None, keepdims=False):
    """log(mean(exp(xs))), computed stably by factoring out the maximum. Supports ragged tensors."""
    if not ops.is_tensor(xs):
        xs = ops.convert_to_tensor(xs)
    return _log_mean_exp(xs, axis, keepdims, 1.0)


def _log_mean_exp(xs: Any, axis: Any, keepdims: bool, alpha: Any) -> Any:
    # A trainable scale must never multiply an infinite value in the backward pass.
    scaled = xs * alpha
    if ops.is_tensor(alpha):
        finite = ops.is_finite(xs)
        safe_xs = ops.where(finite, xs, ops.zeros_like(xs))
        scaled = ops.where(finite, safe_xs * alpha, ops.stop_gradient(scaled))

    maximum = ops.stop_gradient(ops.reduce_max(scaled, axis=axis, keepdims=True))
    # All false, or a false entry dominating a smooth minimum. Keep the infinite
    # value but differentiate only finite rows, avoiding inf - inf and log(0).
    regular = ops.is_finite(maximum)
    center = ops.where(regular, maximum, ops.zeros_like(maximum))
    shifted = ops.where(regular, scaled, ops.zeros_like(scaled)) - center
    correction = ops.log(ops.reduce_mean(ops.exp(shifted), axis=axis, keepdims=True))
    if ops.is_tensor(alpha) or abs(alpha) < 1e-4:
        # Near zero exp rounds to one. Use expm1 there, avoiding log1p(-1)
        # when one class dominates a large group.
        delta = ops.reduce_mean(ops.expm1(shifted), axis=axis, keepdims=True)
        near = delta > -0.5
        precise = ops.log1p(ops.where(near, delta, ops.zeros_like(delta)))
        correction = ops.where(near, precise, correction)
    result = ops.where(regular, (center + correction) / alpha, ops.stop_gradient(maximum / alpha))
    return result if keepdims else ops.squeeze(result, axis=axis)


def log1mexp(x):
    """log(1 - exp(x)) for x <= 0, computed stably.

    Each formula is accurate on one side of -log(2) (Mächler, "Accurately Computing
    log(1 - exp(-|a|))", 2012). Each branch only gets the inputs it is used for, so that the
    other branch cannot send a NaN gradient through `where`.
    """
    near_zero = x > -np.log(2.0)
    x_near_zero = ops.where(near_zero, x, -1.0)
    x_far = ops.where(near_zero, -1.0, x)
    return ops.where(near_zero, ops.log(-ops.expm1(x_near_zero)), ops.log1p(-ops.exp(x_far)))

"""Fuzzy operators in the logarithm space, for log-LTN.

They take and return log truth degrees, in (-inf, 0]. See Badreddine et al., "logLTN:
Differentiable Fuzzy Logic in the Logarithm Space" (https://arxiv.org/abs/2306.14546).
"""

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

    def __call__(self, x, stable=None):
        stable = self.stable if stable is None else stable
        if stable:
            x = x + np.log1p(-fuzzy_ops.eps)  # log((1 - eps) * exp(x))
        return log1mexp(x)


class And_Sum:
    """Product t-norm in log space: log(xy) = log(x) + log(y)."""

    def __call__(self, x, y):
        return x + y


class Or_Max:
    """Maximum t-conorm in log space: log(max(x, y)) = max(log(x), log(y))."""

    def __call__(self, x, y):
        return ops.maximum(x, y)


class Or_LogMeanExp:
    """Smooth maximum of two log truth degrees, bounded above by their maximum."""

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def __call__(self, x, y, alpha=None):
        alpha = self.alpha if alpha is None else alpha
        return log_mean_exp(alpha * ops.stack([x, y], axis=-1), axis=-1) / alpha


class Aggreg_Max:
    """Existential quantification with the maximum aggregator, in log space."""

    def __call__(self, xs, axis=None, keepdims=False):
        return ops.reduce_max(xs, axis=axis, keepdims=keepdims)

    empty_value = -np.inf  # log(0)


class Aggreg_Sum:
    """Universal quantification with the product aggregator, in log space."""

    def __call__(self, xs, axis=None, keepdims=False):
        return ops.reduce_sum(xs, axis=axis, keepdims=keepdims)


class Aggreg_Mean:
    """Universal quantification with the mean of log truth degrees (a geometric mean).

    Unlike `Aggreg_Sum`, it does not depend on the batch size, so that formulas quantified over
    domains of different sizes weigh the same in the loss ("batch-size invariance" in the paper).
    """

    def __call__(self, xs, axis=None, keepdims=False):
        return ops.reduce_mean(xs, axis=axis, keepdims=keepdims)


class Aggreg_LogMeanExp:
    """Existential quantification with a smooth maximum, bounded above by the maximum.

    Its result lies in [max(xs) - log(n)/alpha, max(xs)], so it stays a log truth degree
    (unlike LogSumExp, which can exceed 0). `alpha` sets how close it is to the maximum.
    """

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def __call__(self, xs, axis=None, keepdims=False, alpha=None):
        alpha = self.alpha if alpha is None else alpha
        return log_mean_exp(alpha * xs, axis=axis, keepdims=keepdims) / alpha

    @property
    def empty_value(self) -> "ops.Tensor":
        """An empty smooth maximum is false and an empty smooth minimum is true."""
        return ops.where(self.alpha < 0, 0.0, -np.inf)


def log_mean_exp(xs, axis=None, keepdims=False):
    """log(mean(exp(xs))), computed stably by factoring out the maximum. Supports ragged tensors."""
    max_xs = ops.stop_gradient(ops.reduce_max(xs, axis=axis, keepdims=True))
    # all -inf (every truth degree is 0): factor out 0 instead, to avoid -inf - (-inf) = nan
    max_xs = ops.where(ops.is_finite(max_xs), max_xs, ops.zeros_like(max_xs))
    result = ops.log(ops.reduce_mean(ops.exp(xs - max_xs), axis=axis, keepdims=True)) + max_xs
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

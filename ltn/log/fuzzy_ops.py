"""Fuzzy operators in the logarithm space, for log-LTN.

They take and return log truth degrees, in (-inf, 0]. See Badreddine et al., "logLTN:
Differentiable Fuzzy Logic in the Logarithm Space" (https://arxiv.org/abs/2306.14546).
"""

import tensorflow as tf


class And_Sum:
    """Product t-norm in log space: log(xy) = log(x) + log(y)."""

    def __call__(self, x, y):
        return x + y


class Or_Max:
    """Maximum t-conorm in log space: log(max(x, y)) = max(log(x), log(y))."""

    def __call__(self, x, y):
        return tf.maximum(x, y)


class Or_LogMeanExp:
    """Smooth maximum of two log truth degrees, bounded above by their maximum."""

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def __call__(self, x, y, alpha=None):
        alpha = self.alpha if alpha is None else alpha
        return log_mean_exp(alpha * tf.stack([x, y], axis=-1), axis=-1) / alpha


class Aggreg_Max:
    """Existential quantification with the maximum aggregator, in log space."""

    def __call__(self, xs, axis=None, keepdims=False):
        return tf.reduce_max(xs, axis=axis, keepdims=keepdims)


class Aggreg_Sum:
    """Universal quantification with the product aggregator, in log space."""

    def __call__(self, xs, axis=None, keepdims=False):
        return tf.reduce_sum(xs, axis=axis, keepdims=keepdims)


class Aggreg_Mean:
    """Universal quantification with the mean of log truth degrees (a geometric mean).

    Unlike `Aggreg_Sum`, it does not depend on the batch size, so that formulas quantified over
    domains of different sizes weigh the same in the loss ("batch-size invariance" in the paper).
    """

    def __call__(self, xs, axis=None, keepdims=False):
        return tf.reduce_mean(xs, axis=axis, keepdims=keepdims)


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


def log_mean_exp(xs, axis=None, keepdims=False):
    """log(mean(exp(xs))), computed stably by factoring out the maximum. Supports ragged tensors."""
    max_xs = tf.stop_gradient(tf.reduce_max(xs, axis=axis, keepdims=True))
    # all -inf (every truth degree is 0): factor out 0 instead, to avoid -inf - (-inf) = nan
    max_xs = tf.where(tf.math.is_finite(max_xs), max_xs, tf.zeros_like(max_xs))
    result = tf.math.log(tf.reduce_mean(tf.exp(xs - max_xs), axis=axis, keepdims=True)) + max_xs
    return result if keepdims else tf.squeeze(result, axis=axis)

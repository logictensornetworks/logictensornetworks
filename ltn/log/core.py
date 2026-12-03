"""log-LTN: grounding formulas with log truth degrees.

See Badreddine et al., "logLTN: Differentiable Fuzzy Logic in the Logarithm Space"
(https://arxiv.org/abs/2306.14546). Formulas are best written in negation normal form, with
negations only on predicates (`Predicate.nlog`); `fuzzy_ops.Not_Std` negates other formulas.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import tensorflow as tf

from ltn import core, fuzzy_ops


class LogFormula(core.Expression):
    """A formula grounded with log truth degrees, in (-inf, 0]."""

    def _copy(self) -> LogFormula:
        return LogFormula(self.tensor, self.free_vars.copy())

    def sat(self) -> core.Formula:
        """The truth degrees, in [0, 1]."""
        return core.Formula(tf.exp(self.tensor), self.free_vars.copy())


class Predicate(core.Predicate):
    """A predicate that can also be grounded in log space, with `log` and `nlog`.

    Calling it directly returns truth degrees in [0, 1], as with `ltn.Predicate`.
    """

    def __init__(self, model: tf.keras.Model) -> None:
        super().__init__(model)
        self._log_model: core._Model | None = None
        self._nlog_model: core._Model | None = None

    @classmethod
    def FromLogits(
        cls,
        logits_model: tf.keras.Model,
        activation_function: str,
        with_class_indexing: bool = True,
    ) -> Predicate:
        """Like `ltn.Predicate.FromLogits`, with `log` and `nlog` computed stably from logits."""
        predicate = super().FromLogits(logits_model, activation_function, with_class_indexing)
        log_activation, nlog_activation = _LOG_ACTIVATIONS[activation_function]
        with_class_indexing = with_class_indexing or activation_function == "softmax"
        predicate._log_model, predicate._nlog_model = (
            core._Model(
                core._FromLogitsModel(
                    logits_model, activation, with_class_indexing, name=f"{name}_tf_model"
                ),
                with_feature_dims=False,
            )
            for activation, name in [
                (log_activation, f"log_{activation_function}"),
                (nlog_activation, f"nlog_{activation_function}"),
            ]
        )
        return predicate

    def log(self, inputs: core.Term | list[core.Term], *args: Any, **kwargs: Any) -> LogFormula:
        """log(P(inputs)): the log truth degrees of the predicate."""
        if self._log_model is not None:
            expr = self._log_model(inputs, *args, **kwargs)
        else:
            expr = self(inputs, *args, **kwargs)
            expr.tensor = tf.math.log(fuzzy_ops.not_zeros(expr.tensor))
        return LogFormula(expr.tensor, expr.free_vars)

    def nlog(self, inputs: core.Term | list[core.Term], *args: Any, **kwargs: Any) -> LogFormula:
        """log(1 - P(inputs)): the log truth degrees of the negated predicate."""
        if self._nlog_model is not None:
            expr = self._nlog_model(inputs, *args, **kwargs)
        else:
            expr = self(inputs, *args, **kwargs)
            expr.tensor = tf.math.log1p(-fuzzy_ops.not_ones(expr.tensor))
        return LogFormula(expr.tensor, expr.free_vars)


def _nlog_sigmoid(logits: tf.Tensor) -> tf.Tensor:
    """log(1 - sigmoid(z)) = log(sigmoid(z)) - z, which stays finite for large z."""
    return tf.math.log_sigmoid(logits) - logits


def _nlog_softmax(logits: tf.Tensor) -> tf.Tensor:
    """log(1 - softmax(z)_i) = log(sum_{j != i} exp(z_j)) - log(sum_j exp(z_j)), stably."""
    n_classes = tf.shape(logits)[-1]
    # other_logits[..., i, j] is z_j for j != i, and -inf for j == i
    other_logits = logits[..., tf.newaxis, :] + tf.where(
        tf.eye(n_classes, dtype=tf.bool), -np.inf, 0.0
    )
    return tf.reduce_logsumexp(other_logits, axis=-1) - tf.reduce_logsumexp(
        logits, axis=-1, keepdims=True
    )


_LOG_ACTIVATIONS: dict[str, tuple[Callable, Callable]] = {
    "sigmoid": (tf.math.log_sigmoid, _nlog_sigmoid),
    "softmax": (tf.nn.log_softmax, _nlog_softmax),
}


class Wrapper_Connective(core.Wrapper_Connective):
    """Connective on log formulas, e.g. `Wrapper_Connective(ltn.log.fuzzy_ops.And_Sum())`."""

    formula_class = LogFormula


class Wrapper_Quantifier(core.Wrapper_Quantifier):
    """Quantifier on log formulas. Over an empty domain, forall is log(1) and exists is log(0)."""

    formula_class = LogFormula
    empty_semantics = {"forall": 0.0, "exists": -np.inf}


class Wrapper_Formula_Aggregator(core.Wrapper_Formula_Aggregator):
    """Aggregator of closed log formulas, e.g. to compute the satisfaction of a knowledge base."""

    formula_class = LogFormula
